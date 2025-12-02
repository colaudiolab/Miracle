# -*- coding: utf-8 -*-
# 结合MMAL的思想，加入多模态分类loss
import torch
from os import path
from tqdm import tqdm
from typing import Any, Dict, Optional, Sequence
from utils import set_weight_decay, validate
from torch._prims_common import DeviceLikeType
from .Buffer import RandomBuffer
from torch.nn import DataParallel
from .Learner import Learner, loader_t
from .AnalyticLinear import AnalyticLinear, RecursiveLinear
import copy
import numpy as np
from torch.utils.data import Dataset, DataLoader
from .mrfa import MRFA
import librosa

class FusionModel(torch.nn.Module):
    def __init__(self, backbone, backbone_output, nb_classes):
        super().__init__()
        self.backbone = backbone
        self.backbone_output = backbone_output
        self.nb_classes = nb_classes
        self.fc = torch.nn.Linear(backbone_output, nb_classes)
    def forward(self, video, audio, train=True, phase=0):
        out = self.backbone(video, audio)
        video_out, audio_out, x = out['video'], out['audio'], out['features']
        x = self.fc(x)
        outputs = {'logits':x, 'video':video_out, 'audio':audio_out, "features":out['features']}
        return outputs

class ACIL(torch.nn.Module):
    def __init__(
        self,
        backbone_output: int,
        backbone: torch.nn.Module = torch.nn.Flatten(),
        buffer_size: int = 8192,
        gamma: float = 1e-3,
        device=None,
        dtype=torch.double,
        linear: type[AnalyticLinear] = RecursiveLinear,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.backbone = backbone
        self.backbone_output = backbone_output
        self.buffer_size = buffer_size
        
        
        if isinstance(backbone_output, tuple):
            fusion_output = backbone_output[0]
            video_output = backbone_output[1]
            audio_output = backbone_output[2]
        else:
            fusion_output, video_output, audio_output = backbone_output, backbone_output, backbone_output
        self.buffer = RandomBuffer(fusion_output, buffer_size, **factory_kwargs)
        self.buffer_video = RandomBuffer(video_output, buffer_size, **factory_kwargs)
        self.buffer_audio = RandomBuffer(audio_output, buffer_size, **factory_kwargs)
        self.analytic_linear = linear(buffer_size, gamma, **factory_kwargs)
        self.analytic_linear_video = linear(buffer_size, gamma, **factory_kwargs)
        self.analytic_linear_audio = linear(buffer_size, gamma, **factory_kwargs)
        self.eval()
        self.fc = self.analytic_linear

    @torch.no_grad()
    def feature_expansion(self, video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        outs = self.backbone(video, audio)
        video_out, audio_out, x = outs['video'], outs['audio'], outs['features']
        return self.buffer(x), self.buffer_video(video_out), self.buffer_audio(audio_out)

    @torch.no_grad()
    def forward(self, video: torch.Tensor, audio: torch.Tensor, train=True, phase: int=0) -> torch.Tensor:
        x_out, video_out, audio_out = self.feature_expansion(video, audio)
        fusion_logits = self.analytic_linear(x_out)
        video_logits = self.analytic_linear_video(video_out)
        audio_logits = self.analytic_linear_audio(audio_out)
        outs = {'logits':fusion_logits + (video_logits + audio_logits)/2} # nb_class == 2
        # outs = {'logits':fusion_logits + video_logits*2 + audio_logits} # nb_class > 2 version: v4
        
        return outs

    @torch.no_grad()
    def fit(self, video: torch.Tensor, audio: torch.Tensor, y: torch.Tensor, video_label: torch.Tensor, audio_label: torch.Tensor, phase: int = 0, *args, **kwargs) -> None:
        Y = torch.nn.functional.one_hot(y)
        V = torch.nn.functional.one_hot(video_label)
        A = torch.nn.functional.one_hot(audio_label)
        X, video_out, audio_out = self.feature_expansion(video, audio)
        self.analytic_linear_video.fit(video_out, V)
        self.analytic_linear_audio.fit(audio_out, A)

        # residual_Y = self.analytic_linear_video(video_out) - self.analytic_linear_audio(audio_out)
        # self.analytic_linear.fit(X, residual_Y)

        # version v4
        residual_Y = (2 * Y - self.analytic_linear_video(video_out) - self.analytic_linear_audio(audio_out)) / 2
        self.analytic_linear.fit(X, residual_Y)
        

    @torch.no_grad()
    def update(self) -> None:
        self.analytic_linear.update()
        self.analytic_linear_video.update()
        self.analytic_linear_audio.update()
    
    @torch.no_grad()
    def get_feature(self, video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(video, audio)
        return outputs['features']

    @torch.no_grad()
    def fit_features(self, features: torch.Tensor, y: torch.Tensor, phase: int = 0, *args, **kwargs):
        Y = torch.nn.functional.one_hot(y)
        features = self.buffer(features)
        self.analytic_linear.fit(features, Y)


class xmfewshotLearner(Learner):
    def __init__(
        self,
        args: Dict[str, Any],
        backbone: torch.nn.Module,
        backbone_output: int,
        data_manager, 
        CL_type: str,
        device=None,
        all_devices: Optional[Sequence[DeviceLikeType]] = None,
    ) -> None:
        super().__init__(args, backbone, backbone_output, data_manager, device, all_devices)
        self.learning_rate: float = args["learning_rate"]
        self.buffer_size: int = args["buffer_size"]
        self.gamma: float = args["gamma"]
        self.base_epochs: int = args["base_epochs"]
        self.warmup_epochs: int = args["warmup_epochs"]
        self.alpha: float = args['alpha']
        self.make_model()
        self.CL_type: str = CL_type
        self.nb_classes: int = 0

        p=0.00005
        self.perturb_p = np.array([p,p,p,p,p])
        self.perturb_all = False
        self.strategy='aug'
        # self.methods = ['noise', 'audio_pitch']
        self.methods = ['noise', 'audio_pitch', 'video_shuffle', 'frequency_perturbation', 'color_jitter']
        self.MRFA = MRFA()


    def base_training(
        self,
        train_loader: loader_t,
        val_loader: loader_t,
        baseset_size: int,
    ) -> None:
        self.nb_classes = baseset_size
        model = FusionModel(self.backbone, self.backbone_output, baseset_size).to(self.device, non_blocking=True)
        model = self.wrap_data_parallel(model)

        if self.args["separate_decay"]:
            params = set_weight_decay(model, self.args["weight_decay"])
        else:
            params = model.parameters()
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, params),
                           lr=self.learning_rate, betas=(0.9, 0.999), eps=1e-08)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)
        criterion = torch.nn.CrossEntropyLoss().to(self.device, non_blocking=True)
        criterion_supcon = SupConLoss(self.device)

        best_acc = 0.0
        logging_file_path = path.join(self.args["saving_root"], "base_training.csv")
        logging_file = open(logging_file_path, "w", buffering=1)
        print(
            "epoch",
            "best_acc@1",
            "loss",
            "acc@1",
            "acc@5",
            "f1-micro",
            "training_loss",
            "training_acc@1",
            "training_acc@5",
            "training_f1-micro",
            "training_learning-rate",
            file=logging_file,
            sep=",",
        )

        for epoch in range(self.base_epochs + 1):
            if epoch != 0:
                print(
                    f"Base Training - Epoch {epoch}/{self.base_epochs}",
                    f"(Learning Rate: {optimizer.state_dict()['param_groups'][0]['lr']})",
                )
                model.train()
                for indecs, X, y,_ in tqdm(train_loader, "Training"):
                    video, audio = X
                    video = video.to(self.device, non_blocking=True)
                    audio = audio.to(self.device, non_blocking=True)
                    video_label, audio_label, y = y
                    y: torch.Tensor = y.to(self.device, non_blocking=True)
                    video_label: torch.Tensor = video_label.to(self.device, non_blocking=True)
                    audio_label: torch.Tensor = audio_label.to(self.device, non_blocking=True)
                    assert y.max() < baseset_size

                    optimizer.zero_grad(set_to_none=True)
                    outs = model(video, audio)
                    video_out, audio_out, logits, fusion_feature = outs['video'], outs['audio'], outs['logits'], outs['features']
                    loss_v = criterion(video_out, video_label)
                    loss_a = criterion(audio_out, audio_label)
                    loss_f = criterion(logits, y)
                    loss1 = (loss_v + loss_a + loss_f)/3
                    # loss1: torch.Tensor = criterion(logits, y)
                    loss2 = criterion_supcon(fusion_feature, y)
                    loss3 = self._orthogonality_loss(fusion_feature, y)
                    loss = loss1 + loss2 * (1-self.alpha) + loss3 * self.alpha
                    # loss = loss1 + loss2*0.3
                    # loss = loss1
                    loss.backward()
                    optimizer.step()
                    # break
                scheduler.step()

            # Validation on training set
            model.eval()
            val_meter = validate(model, val_loader, baseset_size, desc="Testing")
            if val_meter.accuracy > best_acc:
                best_acc = val_meter.accuracy
                self.save_object(
                    model.state_dict(),
                    "model.pth",
                )

            # Validation on testing set
            print(
                f"loss: {val_meter.loss:.4f}",
                f"acc@1: {val_meter.accuracy * 100:.3f}%",
                f"auc: {val_meter.auc * 100:.3f}%",
                f"f1-micro: {val_meter.f1_micro * 100:.3f}%",
                f"best_acc@1: {best_acc * 100:.3f}%",
                sep="    ",
            )
            print(
                epoch,
                best_acc,
                val_meter.loss,
                val_meter.accuracy,
                val_meter.auc,
                val_meter.f1_micro,
                optimizer.state_dict()["param_groups"][0]["lr"],
                file=logging_file,
                sep=",",
            )
        logging_file.close()
        self.model = self.load_object(model, "model.pth")
        self.backbone = self.model.backbone
        self.backbone.eval()
        self.make_model()


    def make_model(self) -> None:
        self.model = ACIL(
            self.backbone_output,
            self.wrap_data_parallel(self.backbone),
            self.buffer_size,
            self.gamma,
            device=self.device,
            dtype=torch.double,
            linear=RecursiveLinear,
        )

    # @torch.no_grad()
    def learn(
        self,
        # data_loader: loader_t,
        dataset,
        incremental_size: int,
        phase: int,
        nb_classes: int,
        desc: str = "Incremental Learning",
    ) -> None:
        print(self.model.analytic_linear.weight.shape, phase)
        # if desc == 'Re-align': return # finetune
        base_num_samples = dataset.original_dataset_length
        IL_batch_size = dataset.IL_batch_size
        num_workers = dataset.num_workers
        dataset = dataset.subset_at_phase(phase)
        data_loader = DataLoader(
            dataset, batch_size=IL_batch_size, shuffle=True, num_workers=num_workers, drop_last=True
        )
        # if desc == 'Incremental Learning':
        #     ps_generator = GaussianGenerator(self.device)
        #     ps_generator.init(self.model, data_loader)

        if desc == 'Incremental Learning':
            self.MRFA.register_perturb_forward_prehook(self.model, "GAT")
        self.model.eval()
        for indices, X, y,_ in tqdm(data_loader, desc=desc, leave=False, ncols=50):
            video, audio = X
            video = video.to(self.device, non_blocking=True)
            audio = audio.to(self.device, non_blocking=True)
            
            video_label, audio_label, y = y
            y: torch.Tensor = y.to(self.device, non_blocking=True)

            if desc == 'Incremental Learning' and (((perturb_indices := indices - base_num_samples) >= 0).any() or self.perturb_all):
                print('perturb_indices', perturb_indices)
                perturb_mask = perturb_indices >= 0 if not self.perturb_all else indices >= 0
                perturb_indices = perturb_indices[perturb_mask]
                self._feature_augment(video, audio, y, perturb_mask, perturb_indices)
            self.model.fit(video, audio, y, video_label, audio_label, increase_size=incremental_size)

            # if desc == 'Incremental Learning':
            #     real, fake = ps_generator(y.shape[0])
            #     self.model.fit_features(real, y)
            #     self.model.fit_features(fake, y)

            self.MRFA._init_inbatch_properties()
            aug_video, aug_audio = None, None
            if self.strategy == "aug" and desc == 'Incremental Learning':
                for method in self.methods:
                    aug_video, aug_audio = self._augment(video, audio, method=method, strength=1)
                    if ((perturb_indices := indices - base_num_samples) >= 0).any() or self.perturb_all:
                        perturb_mask = perturb_indices >= 0 if not self.perturb_all else indices >= 0
                        perturb_indices = perturb_indices[perturb_mask]
                        self._feature_augment(video, audio, y, perturb_mask, perturb_indices)
                    self.model.fit(aug_video, aug_audio, y, video_label, audio_label, increase_size=incremental_size)
                    self.MRFA._init_inbatch_properties()

        # params = self.model.parameters()
        # optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, params),
        #                    lr=self.learning_rate, betas=(0.9, 0.999), eps=1e-08)
        # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)
        # criterion = torch.nn.CrossEntropyLoss().to(self.device, non_blocking=True)
        # self.model.train()
        # for epoch in range(self.base_epochs):
        #     for indecs, X, y,_ in tqdm(data_loader, desc=desc, leave=False, ncols=50):
        #         video, audio = X
        #         video = video.to(self.device, non_blocking=True)
        #         audio = audio.to(self.device, non_blocking=True)
        #         video_label, audio_label, y = y
        #         y: torch.Tensor = y.to(self.device, non_blocking=True)

        #         optimizer.zero_grad(set_to_none=True)
        #         outs = self.model(video, audio)
        #         logits = outs['logits']
        #         loss = criterion(logits, y)
        #         loss.backward()
        #         optimizer.step()
        #     scheduler.step()

    
    def before_validation(self, phase: int) -> None:
        self.model.update()
        self.save_object(
            self.model.state_dict(),
            f"model_{phase}.pth"
        )

    def inference(self, video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        return self.model(video, audio)

    @torch.no_grad()
    def wrap_data_parallel(self, model: torch.nn.Module) -> torch.nn.Module:
        if self.all_devices is not None and len(self.all_devices) > 1:
            return DataParallel(model, self.all_devices, output_device=self.device) # type: ignore
        return model

    def load_model(self, baseset_size, state_dict, data_loader):
        print('loading pretrained model')
        self.nb_classes = baseset_size
        model = FusionModel(self.backbone, self.backbone_output, baseset_size).to(self.device, non_blocking=True)
        model.load_state_dict(state_dict)
        model = self.wrap_data_parallel(model)
        self.backbone = model.backbone

        self.backbone.eval()
        self.make_model()
        # self.model = model
    
    def _augment(self, video, audio, method=None, strength=1):
        def frequency_perturbation(frame, strength=0.01):
            from scipy.fftpack import dct, idct
            dct_frame = np.zeros_like(frame)
            C, h,w = frame.shape
            for c in range(C):
                dct_frame[c] = dct(dct(frame[c], axis=0),axis=1)
            
            noise = np.random.uniform(-strength,strength,(C,h//4,w//4)) #仅扰动低频区域
            dct_frame[:, :h//4,:w//4]+= noise
            return idct(idct(dct_frame,axis=0),axis=1).clip(0, 255)

        if method == "noise":
            video_noise = torch.normal(0, 0.1, size=video.shape).to(self.device)    # Gaussian noise
            audio_noise = torch.normal(0, 0.1, size=audio.shape).to(self.device)
            video = video + video_noise
            audio = audio + audio_noise
        elif method == "audio_pitch":
            audio = librosa.effects.pitch_shift(audio.cpu().numpy(), sr=16000,n_steps=np.random.randint(-2,2))
            audio = torch.from_numpy(audio).to(self.device)
        elif method == "frequency_perturbation":
            video = video.view(video.size(0), -1, 3, video.size(2), video.size(3))
            new_video = None
            for i in range(video.size(0)):
                tmp_video = video[i]
                if new_video is None:
                    new_video = torch.stack([torch.from_numpy(frequency_perturbation(frame.cpu().numpy(),strength*0.01)) for frame in tmp_video]).unsqueeze(0)
                else:
                    new_video = torch.cat([new_video, torch.stack([torch.from_numpy(frequency_perturbation(frame.cpu().numpy(),strength*0.01)) for frame in tmp_video]).unsqueeze(0)], dim=0)
            video = new_video.view(new_video.size(0), -1,new_video.size(3), new_video.size(4)).to(self.device)
        elif method == "video_shuffle":
            video = video.view(video.size(0), -1, 3, video.size(2), video.size(3))
            indices = torch.randperm(int(video.size(1)*strength*0.02)) # 仅打乱前20%帧
            video[:, :len(indices), :, :, :] = video[:, indices, :, :, :]
            video = video.view(video.size(0), -1, video.size(3), video.size(4))
            # np.random.shuffle(video[:int(len(video)*0.2)])
        elif method == "color_jitter":
            def color_jitter(frame, brightness=0.2, contrast=0.2, saturation=0.2):
                import cv2
                brightness = 0.2
                contrast = 0.2
                saturation = 0.2
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
                if brightness >0:
                    frame[:,:, 2]*= np.random.uniform(1-brightness, 1 + brightness)
                if saturation >0:
                    frame[:,:,1]*= np.random.uniform(1-saturation, 1 + saturation)
                frame = np.clip(frame,0,255).astype(np.float32)
                frame =cv2.cvtColor(frame,cv2.COLOR_HSV2BGR)
                if contrast >0:
                    frame = (frame*255).astype(np.uint8)
                    alpha =np.random.uniform(1-contrast,1+ contrast)
                    frame =cv2.convertScaleAbs(frame, alpha=alpha, beta=0)
                    frame = (frame/255).astype(np.float32)
                    frame = np.clip(frame,0,1)
                return frame
            video = video.view(video.size(0), -1, 3, video.size(2), video.size(3))
            video = video.view(video.size(0), video.size(1), video.size(3), video.size(4),3)
            new_video = None
            for i in range(video.size(0)):
                tmp_video = video[i]
                if new_video is None:
                    new_video = torch.stack([torch.from_numpy(color_jitter(frame.cpu().numpy())) for frame in tmp_video]).unsqueeze(0)
                else:
                    new_video = torch.cat([new_video, torch.stack([torch.from_numpy(color_jitter(frame.cpu().numpy())) for frame in tmp_video]).unsqueeze(0)], dim=0)
            video = new_video.view(new_video.size(0), -1,new_video.size(2), new_video.size(3)).to(self.device)
        return video, audio
    
    def _feature_augment(self, video, audio, y, perturb_mask, perturb_indices):
            return video, audio
    
    def _feature_augment(self, video, audio, y, perturb_mask, perturb_indices):
        self._feature_augment(video[perturb_mask], audio[perturb_mask], y[perturb_mask])

        self.MRFA.feature_augmentation(self.model, video[perturb_mask], audio[perturb_mask], y[perturb_mask], "GAT")

        self.MRFA.perturbation_idices.extend(np.arange(len(perturb_indices)).tolist())

        self.MRFA.perturbation_idices_inbatch.extend(perturb_mask.nonzero().flatten().tolist())
        self.MRFA.perturbation_layers.extend(np.random.randint(0, len(self.perturb_p), len(perturb_indices)).tolist())
        self.MRFA.perturbation_factor = (self.perturb_p[self.MRFA.perturbation_layers] * np.random.rand(len(perturb_indices))).tolist()
    
    def _orthogonality_loss(self, features, labels, tau_o=100.0):
        unique_labels = torch.unique(labels)
        loss = torch.tensor(0.).to(self.device)
        for label in unique_labels:
            positive_features = features[torch.where(labels==label)[0]]
            negative_features = features[torch.where(labels!=label)[0]]
            # tmp_loss = torch.tensor(0.).to(self.device)
            # for positive in positive_features:
            #     for negative in negative_features:
            #         print(positive.shape, negative.shape)
            #         tmp_loss += torch.log(torch.sum(torch.exp(positive * negative / tau_o), dim=1, keepdim=True))
            # tmp_loss = tmp_loss / (positive_features.shape[0] * negative_features.shape[0])
            tmp_loss = torch.log(torch.sum(torch.exp(torch.matmul(positive_features, negative_features.T) / tau_o)))
            loss += tmp_loss
        loss = loss / unique_labels.shape[0]
        return loss
    
class GaussianGenerator(torch.nn.Module):
    def __init__(self, device):
        super(GaussianGenerator, self).__init__()
        self.mean = []
        self.std = []
        self.device = device
    def forward(self, num=1) -> torch.Tensor:
        real = self.shape.unsqueeze(0).repeat(num, 1)
        fake = self.shape.unsqueeze(0).repeat(num, 1)
        for i in range(num):
            real[i] = torch.normal(self.mean[0], self.std[0])
            fake[i] = torch.normal(self.mean[1], self.std[1])
        return real, fake
    
    def init(self, model, dataloader: DataLoader):
        model.eval()
        with torch.no_grad():
            features = []
            labels = []
            for i, (indeces, X, y,index) in enumerate(dataloader):
                _, _, target = y
                video, audio = X
                video = video.to(self.device, non_blocking=True)
                audio = audio.to(self.device, non_blocking=True)
                feature = model.get_feature(video, audio)
                labels.append(target.numpy())
                features.append(feature.cpu().numpy())
        labels_set = np.unique(labels)
        labels = np.array(labels)
        labels = np.reshape(labels, labels.shape[0] * labels.shape[1])
        features = np.array(features)
        self.shape = torch.zeros(features.shape[2])
        features = np.reshape(features, (features.shape[0] * features.shape[1], features.shape[2]))
        
        total_selected_exemplars = []
        for item in labels_set:
            index = np.where(item == labels)[0]
            vectors = features[index]
            class_mean = np.mean(vectors, axis=0)
            std = np.std(vectors, axis=0)
            self.mean.append(torch.from_numpy(class_mean))
            self.std.append(torch.from_numpy(std))

class SupConLoss(torch.nn.Module):

    def __init__(self, device, temperature=1, scale_by_temperature=True):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.scale_by_temperature = scale_by_temperature
        self.device = device

    def forward(self, features, labels=None, mask=None):
        """
        输入:
            features: 输入样本的特征，尺寸为 [batch_size, hidden_dim].
            labels: 每个样本的ground truth标签，尺寸是[batch_size].
            mask: 用于对比学习的mask，尺寸为 [batch_size, batch_size], 如果样本i和j属于同一个label，那么mask_{i,j}=1 
        输出:
            loss值
        """
        features = torch.nn.functional.normalize(features, p=2, dim=1)
        batch_size = features.shape[0]
        # 关于labels参数
        if labels is not None and mask is not None:  # labels和mask不能同时定义值，因为如果有label，那么mask是需要根据Label得到的
            raise ValueError('Cannot define both `labels` and `mask`') 
        elif labels is None and mask is None: # 如果没有labels，也没有mask，就是无监督学习，mask是对角线为1的矩阵，表示(i,i)属于同一类
            mask = torch.eye(batch_size, dtype=torch.float32).to(self.device)
        elif labels is not None: # 如果给出了labels, mask根据label得到，两个样本i,j的label相等时，mask_{i,j}=1
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(self.device)
        else:
            mask = mask.float().to(self.device)
        '''
        示例: 
        labels: 
            tensor([[1.],
                    [2.],
                    [1.],
                    [1.]])
        mask:  # 两个样本i,j的label相等时，mask_{i,j}=1
            tensor([[1., 0., 1., 1.],
                    [0., 1., 0., 0.],
                    [1., 0., 1., 1.],
                    [1., 0., 1., 1.]]) 
        '''
        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature)  # 计算两两样本间点乘相似度
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        exp_logits = torch.exp(logits)
        '''
        logits是anchor_dot_contrast减去每一行的最大值得到的最终相似度
        示例: logits: torch.size([4,4])
        logits:
            tensor([[ 0.0000, -0.0471, -0.3352, -0.2156],
                    [-1.2576,  0.0000, -0.3367, -0.0725],
                    [-1.3500, -0.1409, -0.1420,  0.0000],
                    [-1.4312, -0.0776, -0.2009,  0.0000]])       
        '''
        # 构建mask 

        logits_mask = torch.ones_like(mask)- torch.eye(batch_size).to(self.device)  
        positives_mask = mask * logits_mask
        negatives_mask = 1. - mask
        '''
        但是对于计算Loss而言，(i,i)位置表示样本本身的相似度，对Loss是没用的，所以要mask掉
        # 第ind行第ind位置填充为0
        得到logits_mask:
            tensor([[0., 1., 1., 1.],
                    [1., 0., 1., 1.],
                    [1., 1., 0., 1.],
                    [1., 1., 1., 0.]])
        positives_mask:
        tensor([[0., 0., 1., 1.],
                [0., 0., 0., 0.],
                [1., 0., 0., 1.],
                [1., 0., 1., 0.]])
        negatives_mask:
        tensor([[0., 1., 0., 0.],
                [1., 0., 1., 1.],
                [0., 1., 0., 0.],
                [0., 1., 0., 0.]])
        '''        
        num_positives_per_row  = torch.sum(positives_mask , axis=1) # 除了自己之外，正样本的个数  [2 0 2 2] 
        denominator = torch.sum(
        exp_logits * negatives_mask, axis=1, keepdims=True) + torch.sum(
            exp_logits * positives_mask, axis=1, keepdims=True)  
        
        log_probs = logits - torch.log(denominator)
        if torch.any(torch.isnan(log_probs)):
            raise ValueError("Log_prob has nan!")
        

        log_probs = torch.sum(
            log_probs*positives_mask , axis=1)[num_positives_per_row > 0] / num_positives_per_row[num_positives_per_row > 0]
        '''
        计算正样本平均的log-likelihood
        考虑到一个类别可能只有一个样本，就没有正样本了 比如我们labels的第二个类别 labels[1,2,1,1]
        所以这里只计算正样本个数>0的    
        '''
        # loss
        loss = -log_probs
        if self.scale_by_temperature:
            loss *= self.temperature
        loss = loss.mean()
        return loss
