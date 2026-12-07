import torch
import numpy as np
from dataset_loader import XDVideo
from options import parse_args
import pdb
import utils
import os
from models import WSAD
from tqdm import tqdm
from dataset_loader import data
from sklearn.metrics import roc_curve,auc,precision_recall_curve
import prettytable
from sklearn.manifold import TSNE
import pandas as pd
import matplotlib
# 设置后端为 'Agg' 以避免显示图形窗口
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerLine2D
import time
from typing import List, Tuple


def get_predict(test_loader, net):
    load_iter = iter(test_loader)
    frame_predict = []
    with open('uncertain_sigma10_xd.txt', 'w') as f:
        for i in range(len(test_loader.dataset)//5):
            nvid, naud, _label, names = next(load_iter)
            nvid = nvid.cuda()
            naud = naud.cuda()

            _label = _label.cuda()
            res, av_out = net(nvid, naud)

            a_predict = res.cpu().numpy().mean(0)
            fpre = np.repeat(a_predict, 16)

            frame_predict.append(fpre)

    frame_predict = np.concatenate(frame_predict, axis=0)
    return frame_predict

def get_sub_metrics(frame_predict, frame_gt):
    anomaly_mask = np.load('frame_label/xd_anomaly_mask.npy')   #   xd_anomaly_mask.npy xd_real xd_real_anomaly_mask
    sub_predict = frame_predict[anomaly_mask]
    sub_gt = frame_gt[anomaly_mask]
    
    fpr,tpr,_ = roc_curve(sub_gt, sub_predict)
    auc_sub = auc(fpr, tpr)

    precision, recall, th = precision_recall_curve(sub_gt, sub_predict)
    ap_sub = auc(recall, precision)
    return auc_sub, ap_sub


def get_metrics(frame_predict, frame_gt):
    metrics = {}
    
    fpr,tpr,_ = roc_curve(frame_gt, frame_predict)
    metrics['AUC'] = auc(fpr, tpr)
    
    precision, recall, th = precision_recall_curve(frame_gt, frame_predict)
    metrics['AP'] = auc(recall, precision)

    # auc_sub, ap_sub = get_sub_metrics(frame_predict, frame_gt)
    # metrics['AUC_sub'] = auc_sub
    # metrics['AP_sub'] = ap_sub

    return metrics

def test(net, test_loader, test_info, step, model_file = None, sigma = 0.0, shift_steps=0):
    with torch.no_grad():
        net.eval()
        net.flag = "Test"
        if model_file is not None:
            net.load_state_dict(torch.load(model_file))

        #change gt for Xd list/gt.npy   for XDLong gt_long.npy for XdReal gt_real.npy
        frame_gt = np.load("list/gt.npy")
        
        frame_predict = get_predict(test_loader, net)
        # np.save('features_test.npy', av_feats)

        metrics = get_metrics(frame_predict, frame_gt)
        
        test_info['step'].append(step)
        for score_name, score in metrics.items():
            metrics[score_name] = score * 100
            test_info[score_name].append(metrics[score_name])

        return metrics


if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        pdb.set_trace()
    worker_init_fn = None
    if args.seed >= 0:
        utils.set_seed(args.seed)
        worker_init_fn = np.random.seed(args.seed)
    net = WSAD(args.len_feature, flag = "Test", args = args)
    net = net.cuda()

    # change datasets
    test_loader = data.DataLoader(
        XDVideo(root_dir = args.root_dir, mode = 'Test', num_segments = args.num_segments, len_feature = args.len_feature),
            batch_size = 5,
            shuffle = False, num_workers = args.num_workers,
            worker_init_fn = worker_init_fn)

    test_info = {'step': [], 'AUC': [], 'AP': []}
    num_trials = 800
    start = time.time()
    res = test(net, test_loader, test_info, 1, model_file = args.model_path)
    end = time.time()
    avg_latency = (end - start) / num_trials * 1000  # 转为毫秒
    pt = prettytable.PrettyTable()
    pt.field_names = ['AUC', 'AP', 'Latency']
    for k, v in res.items():
        res[k] = round(v, 2)
    # fn = res["FN"] / 100
    pt.add_row([res['AUC'], res['AP'], avg_latency])
    print(pt)
    print()