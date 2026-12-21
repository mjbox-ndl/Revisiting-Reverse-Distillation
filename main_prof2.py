import torch
import torch.nn as nn
import numpy as np
import random
import os
import cv2
import time as _t
_P = None

# dataset.noise uses numba @njit/prange. Numba's default threading layer (tbb/omp) is not
# fork-safe, so DataLoader workers segfault on their first simplex-noise call. Must be set
# before dataset.noise imports numba. setdefault so the shell can still override.
os.environ.setdefault('NUMBA_THREADING_LAYER', 'workqueue')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from torch.nn import functional as F
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import json
import geomloss
from fastprogress import progress_bar
from argparse import ArgumentParser
from model.resnet import resnet18, resnet34, resnet50, wide_resnet50_2
from model.de_resnet import de_resnet18, de_resnet34, de_wide_resnet50_2, de_resnet50
from utils.utils_test import evaluation_multi_proj
from utils.utils_train import MultiProjectionLayer, Revisit_RDLoss, loss_fucntion
from dataset.dataset import MVTecDataset_test, MVTecDataset_train, get_data_transforms, RandomBrightnessContrast

import wandb

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    # Workers fork the parent's numpy/random state, so without this every worker would
    # draw the SAME simplex noise and synth indices. torch.initial_seed() is already
    # per-worker and derived from the global seed, so it keeps runs reproducible.
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    # cv2 spins up a 64-thread pool; forked workers inherit it and segfault on the first
    # cv2 call. One thread per worker is also what we want -- the workers give the
    # parallelism, cv2's internal pool would just oversubscribe the CPU.
    cv2.setNumThreads(0)

def get_args():
    parser = ArgumentParser()
    parser.add_argument('--real_num', default = -1, type=int)
    parser.add_argument('--synth_num', default = -1, type=int)
    parser.add_argument('--data_folder', default = '/workspace/datasets/mvtec/', type=str)
    parser.add_argument('--save_folder', default = './RD++_checkpoint_result', type=str)
    parser.add_argument('--synth_folder', default = None, type=str)
    parser.add_argument('--batch_size', default = 16, type=int)
    parser.add_argument('--image_size', default = 256, type=int)
    parser.add_argument('--detail_training', default='note', type = str)
    parser.add_argument('--proj_lr', default = 0.001, type=float)
    parser.add_argument('--distill_lr', default = 0.005, type=float)
    parser.add_argument('--weight_proj', default = 0.2, type=float)
    parser.add_argument('--classes', nargs="+", default=["carpet", "leather"])
    parser.add_argument('--brightness_range', nargs="+", default=[])
    parser.add_argument('--contrast_range', nargs="+", default=[])
    parser.add_argument('--num_epoch', default = 300, type=int)
    parser.add_argument('--num_eval_epoch', default = 1, type=int)
    parser.add_argument('--num_eval_epoch_start', default = 0, type=int)
    parser.add_argument('--is_adding_noise_for_synth', default = False, type=bool)
    parser.add_argument('--seed', default = 111, type=int)
    parser.add_argument('--num_workers', default = 8, type=int)
    parser.add_argument('--prefetch_factor', default = 4, type=int)
    pars = parser.parse_args()
    return pars

def train(_class_, pars):
    print(_class_)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data_transform, gt_transform = get_data_transforms(pars.image_size, pars.image_size)

    train_path = os.path.join(pars.data_folder, _class_, 'train')
    print('train_path', train_path)
    print('synth_folder', pars.synth_folder)
    test_path = os.path.join(pars.data_folder, _class_)

    if not os.path.exists(pars.save_folder + '/' + _class_):
        os.makedirs(pars.save_folder + '/' + _class_)
    save_model_path  = pars.save_folder + '/' + _class_ + '/' + 'wres50_'+_class_+'.pth'
    if pars.brightness_range and pars.contrast_range:
        brightness = (float(pars.brightness_range[0]), float(pars.brightness_range[1]))
        contrast = (float(pars.contrast_range[0]), float(pars.contrast_range[1]))
        augmentation = RandomBrightnessContrast(brightness, contrast)
        print('augmented', brightness, contrast)
    else:
        augmentation = None
        print('no augmented')
    train_data = MVTecDataset_train(root=train_path, transform=data_transform, real_num=pars.real_num, synth_path=pars.synth_folder, synth_num=pars.synth_num, augmentation=augmentation, is_adding_noise_for_synth=pars.is_adding_noise_for_synth)
    test_data = MVTecDataset_test(root=test_path, transform=data_transform, gt_transform=gt_transform)
    loader_kwargs = {'num_workers': pars.num_workers}
    if pars.num_workers > 0:
        # must be set in the parent too: workers fork from here
        cv2.setNumThreads(0)
        loader_kwargs['persistent_workers'] = True
        loader_kwargs['prefetch_factor'] = pars.prefetch_factor
    loader_gen = torch.Generator()
    loader_gen.manual_seed(pars.seed)
    print(f'DataLoader workers: {pars.num_workers}')
    global _P
    _P = open(os.path.join(pars.save_folder, 'ops.csv'), 'w', buffering=1)
    _P.write('epoch,nb,wall,h2d,enc,proj,projloss,dec,distloss,bwd,opt,acc,gpu_busy\n')

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=pars.batch_size, shuffle=True, pin_memory=True,
                                                  worker_init_fn=seed_worker, generator=loader_gen, **loader_kwargs)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False, pin_memory=True,
                                                  worker_init_fn=seed_worker, **loader_kwargs)

    # Use pretrained ImageNet for encoder
    encoder, bn = wide_resnet50_2(pretrained=True)
    encoder = encoder.to(device)
    bn = bn.to(device)
    encoder.eval()

    decoder = de_wide_resnet50_2(pretrained=False)
    decoder = decoder.to(device)

    proj_layer =  MultiProjectionLayer(base=64).to(device)
    proj_loss = Revisit_RDLoss()
    optimizer_proj = torch.optim.Adam(list(proj_layer.parameters()), lr=pars.proj_lr, betas=(0.5,0.999))
    optimizer_distill = torch.optim.Adam(list(decoder.parameters())+list(bn.parameters()), lr=pars.distill_lr, betas=(0.5,0.999))


    best_score = 0
    best_epoch = 0
    best_auroc_px = 0
    best_auroc_sp = 0
    best_aupro_px = 0

    auroc_px_list = []
    auroc_sp_list = []
    aupro_px_list = []

    loss_proj = []
    loss_distill = []
    total_loss = []

    history_infor = {}


    # set appropriate epochs for specific classes (Some classes converge faster than others)

    if _class_ in ['carpet','leather']:
        num_epoch = 10
    elif _class_ in ['grid','tile']:
        num_epoch = 260
    elif _class_ in ['wood']:
        num_epoch = 100
    elif _class_ in ['cable']:
        num_epoch = 240
    elif _class_ in ['capsule']:
        num_epoch = 300
    elif _class_ in ['hazelnut']:
        num_epoch = 160
    elif _class_ in ['metal_nut']:
        num_epoch = 160
    elif _class_ in ['screw']:
        num_epoch = 280
    elif _class_ in ['toothbrush']:
        num_epoch = 280
    elif _class_ in ['transistor']:
        num_epoch = 300
    elif _class_ in ['zipper']:
        num_epoch = 300
    elif _class_ in ['pill']:
        num_epoch = 200
    elif _class_ in ['bottle']:
        num_epoch = 200
    else:
    # if _class_ in ['aiv_screw', 'aiv_stud']:
        num_epoch = pars.num_epoch

    print(f'with class {_class_}, Training with {num_epoch} Epoch')

    with open(os.path.join(pars.save_folder, _class_, 'auroc_sp_list.txt'), 'w') as f:
        f.write(f'epoch, auroc_sp\n')

    for epoch in tqdm(range(1,num_epoch+1)):
        bn.train()
        proj_layer.train()
        decoder.train()
        loss_proj_running = 0
        loss_distill_running = 0
        total_loss_running = 0

        ## gradient acc
        accumulation_steps = 2

        _KEYS = ('h2d','enc','proj','projloss','dec','distloss','bwd','opt','acc')
        _acc = dict.fromkeys(_KEYS, 0.0)
        _nb = 0
        _gpu_ms = 0.0
        _e0 = torch.cuda.Event(enable_timing=True)
        _e1 = torch.cuda.Event(enable_timing=True)
        _wall0 = _t.perf_counter()

        def _lap():
            torch.cuda.synchronize()
            return _t.perf_counter()

        for i, (img,img_noise,_) in enumerate(train_dataloader):
            _nb += 1
            _e0.record()
            _s = _lap()

            img = img.to(device)
            img_noise = img_noise.to(device)
            _n = _lap(); _acc['h2d'] += _n - _s; _s = _n

            inputs = encoder(img)
            inputs_noise = encoder(img_noise)
            _n = _lap(); _acc['enc'] += _n - _s; _s = _n

            (feature_space_noise, feature_space) = proj_layer(inputs, features_noise = inputs_noise)
            _n = _lap(); _acc['proj'] += _n - _s; _s = _n

            L_proj = proj_loss(inputs_noise, feature_space_noise, feature_space)
            _n = _lap(); _acc['projloss'] += _n - _s; _s = _n

            outputs = decoder(bn(feature_space))#bn(inputs))
            _n = _lap(); _acc['dec'] += _n - _s; _s = _n

            L_distill = loss_fucntion(inputs, outputs)
            loss = L_distill + pars.weight_proj * L_proj
            _n = _lap(); _acc['distloss'] += _n - _s; _s = _n

            loss.backward()
            _n = _lap(); _acc['bwd'] += _n - _s; _s = _n

            if (i + 1) % accumulation_steps == 0:
                optimizer_proj.step()
                optimizer_distill.step()
                # Clear gradients
                optimizer_proj.zero_grad()
                optimizer_distill.zero_grad()
            _n = _lap(); _acc['opt'] += _n - _s; _s = _n

            total_loss_running += loss.detach().double()
            loss_proj_running += L_proj.detach().double()
            loss_distill_running += L_distill.detach().double()
            _n = _lap(); _acc['acc'] += _n - _s

            _e1.record()
            torch.cuda.synchronize()
            _gpu_ms += _e0.elapsed_time(_e1)

        # single GPU->CPU sync per epoch instead of 3 per batch
        total_loss_running = float(total_loss_running)
        loss_proj_running = float(loss_proj_running)
        loss_distill_running = float(loss_distill_running)
        _P.write('%d,%d,%.2f,' % (epoch, _nb, _t.perf_counter() - _wall0)
                 + ','.join('%.2f' % _acc[k] for k in _KEYS)
                 + ',%.2f' % (_gpu_ms / 1000.0) + chr(10))

        if epoch % pars.num_eval_epoch == 0 and epoch >= pars.num_eval_epoch_start:
            auroc_px, auroc_sp, aupro_px = evaluation_multi_proj(encoder, proj_layer, bn, decoder, test_dataloader, device)
            auroc_px_list.append(auroc_px)
            auroc_sp_list.append(auroc_sp)
            aupro_px_list.append(aupro_px)
            loss_proj.append(loss_proj_running)
            loss_distill.append(loss_distill_running)
            total_loss.append(total_loss_running)

            wandb.log({
                'epoch': epoch,
                'auroc_px': auroc_px,
                'auroc_sp': auroc_sp,
                'aupro_px': aupro_px,
                'loss_proj': loss_proj_running,
                'loss_distill': loss_distill_running,
                'total_loss': total_loss_running
                })

            figure = plt.gcf() # get current figure
            figure.set_size_inches(8, 12)
            fig, ax = plt.subplots(3,2, figsize = (8, 12))
            ax[0][0].plot(auroc_px_list)
            ax[0][0].set_title('auroc_px')
            ax[0][1].plot(auroc_sp_list)
            ax[0][1].set_title('auroc_sp')
            ax[1][0].plot(aupro_px_list)
            ax[1][0].set_title('aupro_px')
            ax[1][1].plot(loss_proj)
            ax[1][1].set_title('loss_proj')
            ax[2][0].plot(loss_distill)
            ax[2][0].set_title('loss_distill')
            ax[2][1].plot(total_loss)
            ax[2][1].set_title('total_loss')
            plt.savefig(pars.save_folder + '/' + _class_ + '/monitor_traning.png', dpi = 100)
            # gcf() above and subplots() here each make a figure every epoch; without this
            # 600 of them pile up over 300 epochs and the epoch time drifts 83s -> 104s.
            plt.close('all')

            # Save auroc_sp_list as txt file
            with open(os.path.join(pars.save_folder, _class_, 'auroc_sp_list.txt'), 'a') as f:
                f.write(f'{epoch}, {auroc_sp}\n')

            print('Epoch {}, Sample Auroc: {:.4f}, Pixel Auroc:{:.4f}, Pixel Aupro: {:.4f}'.format(epoch, auroc_sp, auroc_px, aupro_px))


            if (auroc_px + auroc_sp + aupro_px) / 3 > best_score:
                best_score = (auroc_px + auroc_sp + aupro_px) / 3

                best_auroc_px = auroc_px
                best_auroc_sp = auroc_sp
                best_aupro_px = aupro_px
                best_epoch = epoch

                torch.save({'proj': proj_layer.state_dict(),
                        'decoder': decoder.state_dict(),
                            'bn':bn.state_dict()}, save_model_path)

                history_infor['auroc_sp'] = best_auroc_sp
                history_infor['auroc_px'] = best_auroc_px
                history_infor['aupro_px'] = best_aupro_px
                history_infor['epoch'] = best_epoch
                history_path = os.path.join(pars.save_folder + '/' + _class_, 'history.json')
                # if os.path.exists(history_path):
                #     with open(history_path, 'r') as f:
                #         existing_history = json.load(f)
                #     existing_history.update(history_infor)
                #     history_infor = existing_history
                with open(history_path, 'w') as f:
                    json.dump(history_infor, f)
    return best_auroc_sp, best_auroc_px, best_aupro_px




if __name__ == '__main__':
    pars = get_args()
    # Initialize wandb project
    wandb.init(
        project=f'RD++_{"_".join(pars.classes)}',
        name=f'{os.path.basename(pars.save_folder)}',
        config=pars
    )
    config = wandb.config

    print('Training with classes: ', pars.classes)
    all_classes = [ 'carpet','grid','leather','tile','wood','bottle','cable','capsule','hazelnut','metal_nut','pill','screw','toothbrush','transistor','zipper']
    setup_seed(pars.seed)
    metrics = {'class': [], 'AUROC_sample':[], 'AUROC_pixel': [], 'AUPRO_pixel': []}

    # train all_classes
    # for c in all_classes
    for c in pars.classes:
        auroc_sp, auroc_px, aupro_px = train(c, pars)
        print('Best score of class: {}, Auroc sample: {:.4f}, Auroc pixel:{:.4f}, Pixel Aupro: {:.4f}'.format(c, auroc_sp, auroc_px, aupro_px))
        metrics['class'].append(c)
        metrics['AUROC_sample'].append(auroc_sp)
        metrics['AUROC_pixel'].append(auroc_px)
        metrics['AUPRO_pixel'].append(aupro_px)
        pd.DataFrame(metrics).to_csv(f'{pars.save_folder}/metrics_results.csv', index=False)
