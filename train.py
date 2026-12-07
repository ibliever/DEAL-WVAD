import torch

def train(net, normal_loader, abnormal_loader, optimizer, criterion, step, args):
    net.train()
    net.flag = "Train"
    nvid, naud, nlabel, name = next(normal_loader)
    avid, aaud, alabel, name = next(abnormal_loader)
    vid = torch.cat((nvid, avid), 0)
    aud = torch.cat((naud, aaud), 0)
    _label = torch.cat((nlabel, alabel), 0)
    vid = vid.cuda()
    aud = aud.cuda()
    _label = _label.cuda()
    res = net(vid, aud)
    w_mpp_v = min(args.w_mpp_v, args.mmp_cof * step)
    w_mpp_a = min(args.w_mpp_a, args.mmp_cof * step)
    cost, loss = criterion(res, w_mpp_v, w_mpp_a)


    optimizer.zero_grad()
    net.requires_grad = True
    cost.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
    optimizer.step()

    
    return loss