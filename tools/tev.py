from ipc import TevIpc
import torch
from typing import Optional, Dict

class Tev:
    def __init__(self,
                 hostname="192.168.1.73", 
                 port=14158,
                 ):
        self.hostname=hostname
        self.port=port

    def tev_show_tensor(self, img: torch.Tensor, name="temp", channel_names="RGB"):
        """
        Sends the img to the Tev program.
        """
        if img.dim() == 4:
            N, C, H, W = img.shape
        elif img.dim() == 3:
            C, H, W = img.shape
            N = 1
            img = img.unsqueeze(0)
        elif img.dim() == 2:
            H, W = img.shape
            C = 1
            N = 1
            img = img.unsqueeze(0).unsqueeze(0)
        else:
            raise ValueError("img dims are not correct.")

        for i in range(N):

            if C > 3 and len(channel_names) < C:
                channel_names = [str(c) for c in range(C)]
            else:
                channel_names = channel_names[:C]

            with TevIpc(self.hostname, self.port) as tv:
                iter_name = f"{name}_{i:02d}" if N > 1 else name
                tv.close_image(iter_name)
                tv.create_image(iter_name, W, H, channel_names)
                tv.update_image(iter_name, img[i].permute(1, 2, 0).detach().cpu().numpy(), channel_names)


    def tev_show_batch(self, batch: Dict[str, torch.Tensor], name: str = None):
        """
        Send the dictionary to the Tev program.
        """

        if isinstance(batch, torch.Tensor):
            batch = dict(data=batch)

        aovs = list(batch.keys())
        dims = batch[aovs[0]].dim()

        if dims == 5:
            frames, N, C, H, W = batch[aovs[0]].shape
        elif dims == 4:
            N, C, H, W = batch[aovs[0]].shape
            frames = 1
        elif dims == 3:
            C, H, W = batch[aovs[0]].shape
            frames = 1
            N = 1

        channels = []
        for aov in aovs:
            C = batch[aov].shape[-3]
            if C < 4:
                channels += [f"{aov}.{c}" for c in "RGB"[:C]]
            else:
                channels += [f"{aov}.{c}" for c in range(C)]

        with TevIpc(self.hostname, self.port) as tv:
            for batch_idx in range(N):
                for frame in range(frames):
                    if dims == 5:
                        data = torch.cat([batch[aov][frame, batch_idx] for aov in aovs], 0)
                    elif dims == 4:
                        data = torch.cat([batch[aov][batch_idx] for aov in aovs], 0)
                    elif dims == 3:
                        data = torch.cat([batch[aov] for aov in aovs], 0)
                    if name is None:
                        name = f"B{batch_idx:02d}_F{frame:02d}"

                    tv.close_image(name)
                    tv.create_image(name, W, H, channels)
                    tv.update_image(name, data.permute(1, 2, 0).half().detach().cpu().numpy(), channel_names=channels)
                    name = None
