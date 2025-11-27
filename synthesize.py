import torch
import torch.nn as nn
import numpy as np
import hparams as hp
import os

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]=hp.synth_visible_devices

import argparse
import re
from string import punctuation

from fastspeech2 import FastSpeech2
from vocoder import vocgan_generator

from text import text_to_sequence, sequence_to_text
import utils
import audio as Audio

import codecs
from g2pk import G2p
from jamo import h2j

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def kor_preprocess(text):
    g2p=G2p()
    phone = g2p(text)
    print('after g2p: ',phone)
    phone = h2j(phone)
    print('after h2j: ',phone)
    phone = list(filter(lambda p: p != ' ', phone))
    phone = '{' + '}{'.join(phone) + '}'
    print('phone: ',phone)
    phone = re.sub(r'\{[^\w\s]?\}', '{sil}', phone)
    print('after re.sub: ',phone)
    phone = phone.replace('}{', ' ')

    print('|' + phone + '|')
    sequence = np.array(text_to_sequence(phone,hp.text_cleaners))
    sequence = np.stack([sequence])
    return torch.from_numpy(sequence).long().to(device)

def get_FastSpeech2(num):
    # [수정됨] 경로를 우리가 만든 'output/ckpt'로 강제 지정!
    checkpoint_path = os.path.join("output", "ckpt", "checkpoint_{}.pth.tar".format(num))
    print(f"[*] 모델 파일을 찾습니다: {checkpoint_path}")
    
    model = nn.DataParallel(FastSpeech2())
    # map_location=device 추가 (CPU/GPU 호환성)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device)['model'])
    model.requires_grad = False
    model.eval()
    return model

def synthesize(model, vocoder, text, sentence, dur_pitch_energy_aug, prefix='', output_path=None):
    sentence = sentence[:10] 

    try:
        mean_mel, std_mel = torch.tensor(np.load(os.path.join(hp.preprocessed_path, "mel_stat.npy")), dtype=torch.float).to(device)
        mean_f0, std_f0 = f0_stat = torch.tensor(np.load(os.path.join(hp.preprocessed_path, "f0_stat.npy")), dtype=torch.float).to(device)
        mean_energy, std_energy = energy_stat = torch.tensor(np.load(os.path.join(hp.preprocessed_path, "energy_stat.npy")), dtype=torch.float).to(device)
    except:
        # print("Warning: 통계 파일(.npy) 부재. 기본값 사용.") # 로그 너무 많이 뜨면 주석 처리
        mean_mel, std_mel = torch.tensor(0.0).to(device), torch.tensor(1.0).to(device)
        mean_f0, std_f0 = torch.tensor(0.0).to(device), torch.tensor(1.0).to(device)
        mean_energy, std_energy = torch.tensor(0.0).to(device), torch.tensor(1.0).to(device)
        f0_stat = (mean_f0, std_f0)
        energy_stat = (mean_energy, std_energy)

    mean_mel, std_mel = mean_mel.reshape(1, -1), std_mel.reshape(1, -1)
    mean_f0, std_f0 = mean_f0.reshape(1, -1), std_f0.reshape(1, -1)
    mean_energy, std_energy = mean_energy.reshape(1, -1), std_energy.reshape(1, -1)

    src_len = torch.from_numpy(np.array([text.shape[1]])).to(device)
        
    mel, mel_postnet, log_duration_output, f0_output, energy_output, _, _, mel_len = model(text, src_len, dur_pitch_energy_aug=dur_pitch_energy_aug, f0_stat=f0_stat, energy_stat=energy_stat)    

    mel_torch = mel.transpose(1, 2).detach()
    mel_postnet_torch = mel_postnet.transpose(1, 2).detach()
    f0_output = f0_output[0]
    energy_output = energy_output[0]

    mel_torch = utils.de_norm(mel_torch.transpose(1, 2), mean_mel, std_mel)
    mel_postnet_torch = utils.de_norm(mel_postnet_torch.transpose(1, 2), mean_mel, std_mel).transpose(1, 2)
    f0_output = utils.de_norm(f0_output, mean_f0, std_f0).squeeze().detach().cpu().numpy()
    energy_output = utils.de_norm(energy_output, mean_energy, std_energy).squeeze().detach().cpu().numpy()

    if not os.path.exists(hp.test_path):
        os.makedirs(hp.test_path)

    if vocoder is not None:
        if hp.vocoder.lower() == "vocgan":
            save_path = output_path if output_path else os.path.join(hp.test_path, '{}_{}_{}.wav'.format(prefix, hp.vocoder, sentence))
            utils.vocgan_infer(mel_postnet_torch, vocoder, path=save_path)
    
    if output_path is None:
        utils.plot_data([(mel_postnet_torch[0].detach().cpu().numpy(), f0_output, energy_output)], ['Synthesized Spectrogram'], filename=os.path.join(hp.test_path, '{}_{}.png'.format(prefix, sentence)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, default=350000)
    parser.add_argument('--text', type=str, default=None)
    parser.add_argument('--output', type=str, default=None)
    
    args = parser.parse_args()

    dur_pitch_energy_aug = [1.0, 1.0, 1.0]

    print(f"Loading FastSpeech2 Model...")
    model = get_FastSpeech2(args.step).to(device)
    
    # [수정] Vocoder 경로도 우리가 넣은 곳으로 강제 지정!
    if hp.vocoder == 'vocgan':
        # 우리가 파일을 넣은 경로: vocoder/pretrained_models/vctk_pretrained_model_3180.pt
        vocoder_path = os.path.join("vocoder", "pretrained_models", "vctk_pretrained_model_3180.pt")
        print(f"[*] Vocoder 파일을 찾습니다: {vocoder_path}")
        vocoder = utils.get_vocgan(ckpt_path=vocoder_path)
    else:
        vocoder = None    
 
    if args.text is not None:
        sentence = args.text
        print(f"Synthesizing: {sentence}")
        text = kor_preprocess(sentence)
        output_file = args.output if args.output else "output_result.wav"
        synthesize(model, vocoder, text, sentence, dur_pitch_energy_aug, prefix='step_{}'.format(args.step), output_path=output_file)
        
    else:
        # 기본 테스트 모드 (사용 안 함)
        pass