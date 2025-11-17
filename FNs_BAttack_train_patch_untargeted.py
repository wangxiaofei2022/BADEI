# -*- coding: utf-8 -*-
"""
Adversarial patch training
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '1'
import PIL
import torch
from torch.optim import Adam
import load_data
from tqdm import tqdm
from load_data import *
import gc
import matplotlib.pyplot as plt
from torch import autograd
from torchvision import transforms
import subprocess
import patch_config
import sys
import time
import os
import pandas as pd
import wandb
import warnings


warnings.filterwarnings("ignore")

# Expand to show
pd.set_option("display.max_rows", 1000)
pd.set_option("display.max_columns", 1000)


def adv_patch_update(adv_patch_cpu, img_batch, mask_batch):
    aircraft_area = torch.mul(img_batch, mask_batch)
    adv_patch_area = torch.mul(adv_patch_cpu, 1-mask_batch)
    adv_patch_cpu = torch.add(input=aircraft_area, alpha=1, other=adv_patch_area)
    return adv_patch_cpu

def extracted_targeted(mode, output, lab_batch, target_class):

    condition = (lab_batch[0][:, 0] == 0)
    label_xyxy = lab_batch[0][condition, 1:]
    label_number = label_xyxy.shape[0] # int
    label_number = torch.from_numpy(np.array(label_number)).cuda() # torch.Tensor

    if mode in ['yolov2', 'yolov3', 'yolov5n', 'yolov5s', 'yolov5m', 'yolov5l', 'yolov5x']:
        if len(output) == 0:
            output = torch.tensor([[float(0),float(0),float(0),float(0),float(0)]]).cuda()
        target_count = len(output)
        if target_count < label_number: 
            target_xyxyp = torch.zeros(label_number, 5).cuda()
            target_xyxyp[:target_count, :] = output
        else:
            target_xyxyp = output[:label_number, :]
        target_xyxy = target_xyxyp[:, :4] / 1024
        extracted_prob_target = torch.mean(target_xyxyp[:, 4])
    else:
        if mode in ['ssd', 'faster_rcnn', 'cascade_rcnn', 'retinanet', 'foveabox', 'free_anchor',
                        'fsaf', 'reppoints', 'deformable_detr', 'tood', 'atss', 'vfnet']:
            
            if len(output[0][target_class]) == 0:
                output[0][target_class] = torch.tensor([[float(0),float(0),float(0),float(0),float(0)]]).cuda()
            
            target_count = len(output[0][target_class])
            if target_count < label_number: 
                target_xyxyp = torch.zeros(label_number, 5).cuda()
                target_xyxyp[:target_count, :] = output[0][target_class]
            else:
                target_xyxyp = output[0][target_class][:label_number, :]# IndexError: too many indices for tensor of dimension 1 所以label_number加上.Long()
            target_xyxy = target_xyxyp[:, :4] / 1024
            extracted_prob_target = torch.mean(target_xyxyp[:, 4])

        elif mode in ['swin', 'mask_rcnn']:
            if len(output[0][0][target_class]) == 0:
                output[0][0][target_class] = torch.tensor([[float(0),float(0),float(0),float(0),float(0)]]).cuda()
            
            target_count = len(output[0][0][target_class])
            if target_count < label_number: 
                target_xyxyp = torch.zeros(label_number, 5).cuda()
                target_xyxyp[:target_count, :] = output[0][0][target_class]
            else:
                target_xyxyp = output[0][0][target_class][:label_number, :]
            target_xyxy = target_xyxyp[:, :4] / 1024
            extracted_prob_target = torch.mean(target_xyxyp[:, 4])
    loss_target_max = 1 - extracted_prob_target
    loss_box_min = torch.sum(torch.abs(label_xyxy - target_xyxy)) / label_number
    return loss_target_max, loss_box_min


# 
class PatchTrainer(object):
    def __init__(self, mode):
        self.mode = mode
        self.epoch_length = 0
        self.config = patch_config.patch_configs[mode]()
        self.model = self.config.model.eval().cuda()
        self.weight_and_bias = True  # Switch of wandb
        self.yolo = False
        self.target_class = int(patch_config.BaseConfig().target_class)
        if self.mode in ['yolov2', 'yolov3', 'yolov5n', 'yolov5s', 'yolov5m', 'yolov5l', 'yolov5x']:
            self.yolo = True
        if self.yolo:
            self.prob_extractor = self.config.prob_extractor.cuda()  # For detectors from YOLO series Lobj
            self.target_xxyy_p = self.config.prob_target_xyxyp_extractor.cuda()
        else:
            self.InferenceDetector = self.config.InferenceDetector.cuda()  # For detectors from MMDetection Lobj
        # self.prob_extractor = MaxProbExtractor(0, 80, self.config).cuda()

        self.patch_applier = PatchApplier().cuda()
        self.patch_transformer = PatchTransformer().cuda()

        # self.nps_calculator = NPSCalculator(self.config.printfile, self.config.patch_size).cuda()
        self.total_variation = TotalVariation().cuda()  # Ltv

    def train(self):
        """
        Optimize a patch to generate an adversarial example.
        :return: Nothing
        """
        # img_size = self.darknet_model.height
        img_size = self.config.img_size
        batch_size = self.config.batch_size
        n_epochs = 1000
        max_lab = 60  #  最大目标数为60

        adv_patch_cpu = self.generate_patch("gray")
        adv_patch_cpu_original = self.generate_patch("gray")

        adv_patch_cpu.requires_grad_(True)


        train_loader = torch.utils.data.DataLoader(
            RSODDataset(self.config.img_dir, self.config.mask_dir, self.config.lab_dir, max_lab, img_size, shuffle=True),
            batch_size=batch_size,
            shuffle=True,
            num_workers=10)
        self.epoch_length = len(train_loader)
        print(f'One epoch is {len(train_loader)}')

        optimizer: Adam = optim.Adam([adv_patch_cpu], lr=self.config.start_learning_rate, amsgrad=True)
        scheduler = self.config.scheduler_factory(optimizer)

        alpha = 1.5
        # w1 = 1
        # w2 = 1

        if self.weight_and_bias:
            wandb.init(project="Adversarial-attack")
            wandb.watch_called = False  # Re-run the model without restarting the runtime, unnecessary after our next release
            wandb.watch(self.model, log="all")
            wandb.log({
                "alpha": alpha,
                # "w1": w1,
                # "w2": w2,
                "Detector": self.mode,
                "Patch generation": "A3",
                "Patch size": self.config.patch_size
            })

        et0 = time.time()
        for epoch in range(n_epochs):
            ep_det_loss = 0
            # ep_loss_target_max = 0
            # ep_loss_box_min = 0
            ep_tv_loss = 0
            ep_loss = 0
            for i_batch, (img_batch, mask_batch, lab_batch, img_name) in tqdm(enumerate(train_loader), desc=f'Running epoch {epoch}',
                                                        total=self.epoch_length):
                iteration = self.epoch_length * epoch + i_batch
                # condition = (lab_batch[0][:, 0] == 0)
                # label_xyxy = lab_batch[0][condition, 1:]
                # label_number = label_xyxy.shape[0]
                # print(label_number)

                with autograd.detect_anomaly():
                    img_batch = img_batch.cuda()
                    mask_batch = mask_batch.cuda()
                    # print('===============img=====================', torch.nonzero(img_batch))
                    # print('=================mask===================',mask_batch[mask_batch.nonzero(as_tuple=True)])
                    lab_batch = lab_batch.cuda()
                    adv_patch = adv_patch_cpu.cuda()

                    # Mask operation
                    adv_patch_original = adv_patch_cpu_original.cuda()
                    adv_batch_t = self.patch_transformer(adv_patch, lab_batch, img_size, do_rotate=False,
                                                         rand_loc=False)  # （1，60，3，1024，1024）
                    p_img_batch = self.patch_applier(img_batch, adv_batch_t) 

                    adv_patch_t = adv_patch_update(p_img_batch, img_batch,  mask_batch)
                    
                    # file_name_jpg = str(img_name[0])
                    # file_name, file_extension = os.path.splitext(file_name_jpg)
                    # torchvision.utils.save_image(adv_patch_t, '{}.jpg'.format(file_name))

                    # output_directory = "/mnt/wangxiaofei/adversarial-yolo/test_add_patch"
                    # file_name_jpg = str(img_name[0])
                    # file_name, file_extension = os.path.splitext(file_name_jpg)
                    # output_file_path = os.path.join(output_directory, '{}.jpg'.format(file_name))
                    # torchvision.utils.save_image(adv_patch_t, output_file_path)

                    
                    p_img_batch = F.interpolate(adv_patch_t, (img_size, img_size)) # torch.Size([1, 3, 1024, 1024])


                    if self.yolo:  # For detectors from YOLO series
                        output = self.model(p_img_batch)
                        # print(output, output.size())
                        extracted_prob = self.prob_extractor(output)
                        # print(max_prob, max_prob.size())  # tensor([0.81629], device='cuda:0', grad_fn=<MaxBackward0>) torch.Size([1])
                        target_xyxyp = self.target_xxyy_p(output)
                        # loss_target_max, loss_box_min = extracted_targeted(self.mode, target_xyxyp, lab_batch, self.target_class)
                    else:  # For detectors from MMDetection
                        p_img_batch_cpu = p_img_batch.clone()
                        p_img_batch_cpu = p_img_batch_cpu[0].detach().cpu().numpy()
                        p_img_batch_cpu = p_img_batch_cpu.reshape(1024, 1024, 3)
                        p_img_batch_cpu = p_img_batch_cpu * 255  # (1024, 1024, 3)
                        # print(p_img_batch_cpu.shape)

                        data = self.InferenceDetector(self.model, p_img_batch_cpu)
                        data['img'][0] = p_img_batch
                        output = self.model(return_loss=False, rescale=True, **data)


                        if self.mode in ['ssd', 'faster_rcnn', 'cascade_rcnn', 'retinanet', 'foveabox', 'free_anchor',
                                         'fsaf', 'reppoints', 'deformable_detr', 'tood', 'atss', 'vfnet']:
                            
                            if len(output[0][0]) == 0:
                                # max_prob = torch.tensor(float(0))
                                extracted_prob = torch.tensor(float(0))
                            else:
                                # max_prob = output[0][0][0][4]
                                extracted_prob = torch.mean(output[0][0][:, 4])

                        elif self.mode in ['swin', 'mask_rcnn']:
                            if len(output[0][0][0]) == 0:
                                # max_prob = torch.tensor(float(0))
                                extracted_prob = torch.tensor(float(0))
                            else:
                                # max_prob = output[0][0][0][0][4]
                                extracted_prob = torch.mean(output[0][0][0][:, 4])
                        # loss_target_max, loss_box_min = extracted_targeted(self.mode, output, lab_batch, self.target_class)


                    tv = self.total_variation(adv_patch)
                    tv_loss = tv * alpha
                    det_loss = torch.mean(extracted_prob)
                    # loss_target_max = loss_target_max * w1
                    # loss_box_min = loss_box_min * w2
                    # loss = det_loss + torch.max(tv_loss, torch.tensor(0.1).cuda()) + loss_target_max + loss_box_min
                    loss = det_loss + torch.max(tv_loss, torch.tensor(0.1).cuda())

                    ep_det_loss += det_loss.detach().cpu().numpy()
                    # ep_loss_target_max += loss_target_max.detach().cpu().numpy()
                    # ep_loss_box_min += loss_box_min.detach().cpu().numpy()
                    ep_tv_loss += tv_loss.detach().cpu().numpy()
                    ep_loss += loss

                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    adv_patch_cpu.data.clamp_(0, 1)  # keep patch in image range

                    bt1 = time.time()
                    if self.weight_and_bias:
                        if i_batch % 100 == 0:
                            wandb.log({
                                "Patches": wandb.Image(adv_patch_cpu, caption="patch{}".format(iteration)),
                                "tv_loss": tv_loss,
                                "det_loss": det_loss,
                                # "loss_target_max":loss_target_max,
                                # "loss_box_min":loss_box_min,
                                "total_loss": loss,
                            })
                    if i_batch + 1 >= len(train_loader):
                        print('\n')
            et1 = time.time()
            # print(ep_det_loss, len(train_loader))
            ep_det_loss = ep_det_loss / len(train_loader)
            # ep_loss_target_max = ep_loss_target_max / len(train_loader)
            # ep_loss_box_min = ep_loss_box_min / len(train_loader)
            ep_tv_loss = ep_tv_loss / len(train_loader)
            ep_loss = ep_loss / len(train_loader)

            # im = transforms.ToPILImage('RGB')(adv_patch_cpu)
            # plt.imshow(im)
            # plt.savefig(f'pics/{time_str}_{self.config.patch_name}_{epoch}.png')

            scheduler.step(ep_loss)
            if True:
                print('  EPOCH NR: ', epoch),
                print('EPOCH LOSS: ', ep_loss)
                print('  DET LOSS: ', ep_det_loss)
                # print('  Target_Max LOSS: ', ep_loss_target_max)
                # print('  Box_Min LOSS: ', ep_loss_box_min)
                print('   TV LOSS: ', ep_tv_loss)
                print('EPOCH TIME: ', et1 - et0)
            et0 = time.time()

    def generate_patch(self, type):
        """
        Generate a random patch as a starting point for optimization.

        :param type: Can be 'gray' or 'random'. Whether or not generate a gray or a random patch.123
        :return:
        """
        if type == 'gray':
            adv_patch_cpu = torch.full((3, self.config.patch_size, self.config.patch_size), 0.5)
        elif type == 'random':
            adv_patch_cpu = torch.rand((3, self.config.patch_size, self.config.patch_size))

        return adv_patch_cpu

    def read_image(self, path):
        """
        Read an input image to be used as a patch

        :param path: Path to the image to be read.
        :return: Returns the transformed patch as a pytorch Tensor.
        """
        patch_img = Image.open(path).convert('RGB')
        tf = transforms.Resize((self.config.patch_size, self.config.patch_size))
        patch_img = tf(patch_img)
        tf = transforms.ToTensor()
        adv_patch_cpu = tf(patch_img)
        return adv_patch_cpu


def main():
    trainer = PatchTrainer('swin')
    trainer.train()


if __name__ == '__main__':
    main()
# CUDA_VISIBLE_DEVICES=1 python FNs_BAttack_train_patch_untargeted.py
