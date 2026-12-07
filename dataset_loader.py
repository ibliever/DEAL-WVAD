import torch
import torch.utils.data as data
import os
import numpy as np
import utils 

class XDVideo(data.DataLoader):
    def __init__(self, root_dir, mode, num_segments, len_feature, seed=-1, is_normal=None):
        if seed >= 0:
            utils.set_seed(seed)
        self.data_path=root_dir
        self.mode=mode
        self.num_segments = num_segments
        self.vid_len_feature = 1024
        self.aud_len_feature = 128
        self.feature_path = self.data_path
        split_path = os.path.join("list",'XD_{}.list'.format(self.mode))
        split_path_audio = os.path.join("list",'XD_Ad_{}.list'.format(self.mode))
        split_file = open(split_path, 'r',encoding="utf-8")
        split_file_audio = open(split_path_audio, 'r', encoding="utf-8")
        self.vid_list = []
        self.aud_list = []
        for line in split_file:
            self.vid_list.append(line.split())
        split_file.close()
        for line_aud in split_file_audio:
            self.aud_list.append(line_aud.split())
        split_file_audio.close()
        if self.mode == "Train":
            if is_normal is True:
                self.vid_list = self.vid_list[9525:]
                self.aud_list = self.aud_list[1905:]
            elif is_normal is False:
                self.vid_list = self.vid_list[:9525]
                self.aud_list = self.aud_list[:1905]
            else:
                assert (is_normal == None)
                print("Please sure is_normal = [True/False]")
                self.vid_list=[]
                self.aud_list=[]
        
    def __len__(self):
        return len(self.vid_list)

    def __getitem__(self, index):
        video_feature, audio_feature,label, name = self.get_data(index)
        return video_feature, audio_feature, label, name

    def get_data(self, index):
        vid_name = self.vid_list[index][0]
        aud_name = self.aud_list[index//5][0]
        label=0
        if "_label_A" not in vid_name:
            label=1  
        video_feature = np.load(os.path.join(self.feature_path, vid_name)).astype(np.float32)
        audio_feature = np.load(os.path.join(self.feature_path, aud_name)).astype(np.float32)
        if self.mode == "Train":
            new_feature = np.zeros((self.num_segments, self.vid_len_feature)).astype(np.float32)
            sample_index = np.linspace(0, video_feature.shape[0], self.num_segments+1, dtype=np.uint16)
            for i in range(len(sample_index)-1):
                if sample_index[i] == sample_index[i+1]:
                    new_feature[i,:] = video_feature[sample_index[i],:]
                else:
                    new_feature[i,:] = video_feature[sample_index[i]:sample_index[i+1],:].mean(0)
            video_feature = new_feature

            aud_new_feature = np.zeros((self.num_segments, self.aud_len_feature)).astype(np.float32)
            aud_sample_index = np.linspace(0, audio_feature.shape[0], self.num_segments + 1, dtype=np.uint16)
            for i in range(len(aud_sample_index) - 1):
                if aud_sample_index[i] == aud_sample_index[i + 1]:
                    aud_new_feature[i, :] = audio_feature[aud_sample_index[i], :]
                else:
                    aud_new_feature[i, :] = audio_feature[aud_sample_index[i]:aud_sample_index[i + 1], :].mean(0)
            audio_feature = aud_new_feature

        return video_feature, audio_feature, label, vid_name.split('/')[-1]

