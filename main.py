import pdb
import numpy as np
import torch.utils.data as data
import utils
from utils import cosine_scheduler
import time
import wandb

from options import *

from train import train
from losses import LossComputer_AV
from test import test
from models import WSAD

from dataset_loader import *
from tqdm import tqdm

localtime = time.localtime()
time_ymd = time.strftime("%Y-%m-%d", localtime)
time_hms = time.strftime("%H:%M:%S", localtime)

if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        pdb.set_trace()

    args.log_path = os.path.join(args.log_path, time_ymd, 'xd', args.version)
    args.model_path = os.path.join(args.model_path, time_ymd, 'xd', args.version)
    if not os.path.exists(args.log_path):
        os.makedirs(args.log_path)
    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)
    
    wandb.init(
        project="Trusted-WVAD",
        name=args.version,
        mode="online",
        config={
            'optimization:lr': args.lr[0],
            'optimization:iters': args.num_iters,
            'dataset:dataset': ';xd-violence', #'xd-violence'
            'model:kernel_sizes': args.kernel_sizes,
            'model:channel_ratios': args.ratios,
            'triplet_loss:abn_ratio_sample': args.ratio_sample,
            'triplet_loss:abn_ratio_batch': args.ratio_batch,
        },
        settings=wandb.Settings(code_dir=os.path.dirname(os.path.abspath(__file__))),
        save_code=True,
    )

    worker_init_fn = None

    if args.seed >= 0:
        utils.set_seed(args.seed)
        worker_init_fn = np.random.seed(args.seed)
    
    net = WSAD(args.len_feature,flag = "Train", args=args)
    net = net.cuda()

    # #for XD
    normal_train_loader = data.DataLoader(
        XDVideo(root_dir = args.root_dir, mode = 'Train', num_segments = args.num_segments, len_feature = args.len_feature, is_normal = True),
            batch_size = args.batch_size,
            shuffle = True, num_workers = args.num_workers,
            worker_init_fn = worker_init_fn, drop_last = True)
    abnormal_train_loader = data.DataLoader(
        XDVideo(root_dir = args.root_dir, mode='Train', num_segments = args.num_segments, len_feature = args.len_feature, is_normal = False),
            batch_size = args.batch_size,
            shuffle = True, num_workers = args.num_workers,
            worker_init_fn = worker_init_fn, drop_last = True)
    test_loader = data.DataLoader(
        XDVideo(root_dir = args.root_dir, mode = 'Test', num_segments = args.num_segments, len_feature = args.len_feature),
            batch_size = 5,
            shuffle = False, num_workers = args.num_workers,
            worker_init_fn = worker_init_fn)


    test_info = {'step': [], 'av_AUC': [], 'av_AP': []}
    
    best_auc = 0

    criterion = LossComputer_AV(w_mpp=args.w_mpp, w_kl=args.w_kl)
    optimizer = torch.optim.Adam(net.parameters(), lr = args.lr[0],
        betas = (0.9, 0.999), weight_decay = args.weight_decay)

    best_scores = {
        'best_av_AUC': -1,
        'best_av_AP': -1,
    }

    metric = test(net, test_loader, test_info, 0)
    for step in tqdm(
            range(1, args.num_iters + 1),
            total = args.num_iters,
            dynamic_ncols = True
        ):
        if step > 1 and args.lr[step - 1] != args.lr[step - 2]:
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.lr[step - 1]

        if (step - 1) % len(normal_train_loader) == 0:
            normal_loader_iter = iter(normal_train_loader)

        if (step - 1) % len(abnormal_train_loader) == 0:
            abnormal_loader_iter = iter(abnormal_train_loader)
        losses = train(net, normal_loader_iter, abnormal_loader_iter, optimizer, criterion, step, args)

        wandb.log(losses, step=step)
        if step % args.plot_freq == 0 and step > 0:
            metric = test(net, test_loader, test_info, step)

            if test_info["av_AP"][-1] > best_scores['best_av_AP']:
                current_ap = test_info["av_AP"][-1]
                ap_str = "{:.2f}".format(current_ap).replace(".", "")

                if best_scores['best_av_AP'] != -1:
                    old_ap_str = "{:.2f}".format(best_scores['best_av_AP']).replace(".", "")
                    old_pkl = os.path.join(args.model_path, "xd_best_{}.pkl".format(old_ap_str))
                    old_txt = os.path.join(args.log_path, "xd_best_record_{}.txt".format(old_ap_str))
                    if os.path.exists(old_pkl): os.remove(old_pkl)
                    if os.path.exists(old_txt): os.remove(old_txt)

                utils.save_best_record(test_info, os.path.join(args.log_path, "xd_best_record_{}.txt".format(ap_str)))

                torch.save(net.state_dict(), os.path.join(args.model_path, "xd_best_{}.pkl".format(ap_str)))



            for n, v in metric.items():
                best_name = 'best_' + n
                best_scores[best_name] = v if v > best_scores[best_name] else best_scores[best_name]

        wandb.log(metric, step=step)
        wandb.log(best_scores, step=step)