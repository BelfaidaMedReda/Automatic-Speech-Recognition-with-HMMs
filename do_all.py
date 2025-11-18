# Lab work - HMM-based phonetic decoding 
# T. Hueber - CNRS/GIPSA-lab - 2019
# LINUX MACOS version 
########################################
from __future__ import print_function
from numpy import float32
from random import choice,seed
import numpy as np
import matplotlib.pyplot as plt
import scipy
import scipy.io as sio
import os
from os import listdir, mkdir, system
from os.path import join, isdir, basename, splitext
import pdb # debugger
import glob
from sklearn.model_selection import train_test_split
import librosa
import soundfile as sf
import math
import struct
import subprocess
import re
import pandas as pd

# CONFIG
#########
htk_bin_dir = "htk/bin/linux"; #HTK binaries (can be macos_intel, macos_arm, for windows, use the do_all_win.py script)
audio_dir = "data/wav16"; # audio data
corpus_mlf = "data/Thomas_lemonde_1_150_aligned.mlf"; #phonetic segmentation of audio data 

train_test_ratio=0.2 # train/test data partioning
    
mfcc_config_file = "htk/config/mfcc.cnf"; # acoustic feature extraction 
phonelist = "data/phonelist"; # HMM list (aka list of phonemes)
hmm_proto = "models/proto"; # HMM topology 
final_model_filename = "models/final_model.mmf"


nIte = 15; # number of iteration of the EM alggorithm (Baum-welch)

# decoding options (viterbi decoding)
dict_filename = "lm/dict_phones"
grammar = "lm/grammar_phones"
wip = -20; # model insertion penalty


# Make some noise! 
noise_filename = "data/babble16.wav"
target_snr = +10.; # in dB (warning, should be a float)

# Steps
step_add_noise_train = 0
step_add_noise_test = 0
step_extract_features = 1
step_train = 1
step_hmm_gmm = 1 # 1 to use GMM, 0 for single Gaussian
step_test = 1

#Plotting permissions
enable_plot_herest_likes = 1
enable_plot_hrest_likes = 0

seed2 = 42 # for reproducibility
seed(seed2)

def parse_herest_stats(log_path, itr):
    """
    Parse a HERest stats.log file and extract:
    - phoneme name
    - number of examples
    - min, max, and avg log-likelihood
    """
    pattern = re.compile(
        r'^\s*(\d+)\s+"([^"]+)"\s+(\d+)\s+([\d\.\-eE]+)\s+([\d\.\-eE]+)\s+([\d\.\-eE]+)'
    )

    data = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            match = pattern.match(line)
            if match:
                _, phoneme, n, min_val, max_val, avg_val = match.groups()
                data.append({
                    "iteration": itr,
                    "phoneme": phoneme,
                    "n_examples": int(n),
                    "min_logprob": float(min_val),
                    "max_logprob": float(max_val),
                    "avg_logprob": float(avg_val),
                })

    df = pd.DataFrame(data)
    return df



def run_cmd_capture(cmd, logpath=None):
    """Run shell command, return stdout text and optionally append it to logpath."""
    print("RUN:", cmd)
    proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = proc.stdout
    if logpath:
        with open(logpath, "a", encoding="utf8") as lf:
            lf.write("# CMD: " + cmd + "\n")
            lf.write(out + "\n")
    return out

def extract_likelihoods_from_text(text):
    """Extract only the log-likelihood values (Ave LogProb) from HRest output."""
    likes = []
    # capture le premier float après "Ave LogProb" (avec éventuel signe)
    float_re = re.compile(r"Ave\s+LogProb.*?=\s*([-+]?\d+\.\d+)")
    for line in text.splitlines():
        match = float_re.search(line)
        if match:
            likes.append(float(match.group(1)))
    return likes



################
# SUBFUNCTIONS #
################
def do_extract_mfcc(all_audio_filenames, ind,target_scp_filename):
    if isdir("data/mfcc/") is False:
        mkdir("data/mfcc/")

    all_ind_audio_filenames = [all_audio_filenames[index] for index in ind]

    f = open(target_scp_filename,'w')
    for k in range(np.shape(all_ind_audio_filenames)[0]):
        audio_filename_no_root = basename(all_ind_audio_filenames[k])
        audio_basename = splitext(audio_filename_no_root)[0]
        f.write('data/mfcc/' + audio_basename + '.mfcc\n')

        system(htk_bin_dir + '/HCopy -C ' + mfcc_config_file + ' ' +  all_ind_audio_filenames[k] + ' ' + 'data/mfcc/' + audio_basename + '.mfcc')
        
    f.close()

############################################            
def do_train():
    # Computing variance floors
    print("Computing variance of all features (variance flooring)\n")
    if isdir("models/hmm_0")==False:
        mkdir("models/hmm_0"); 

    system(htk_bin_dir + "/HCompV -T 2 -f 0.01 -m -S " + "data/train.scp" + " -M models/hmm_0 -o models/average.mmf " + hmm_proto)
    
    # Generating hmm template
    system("head -n 1 " + hmm_proto + " > models/hmm_0/init.mmf")
    system("cat models/hmm_0/vFloors >> models/hmm_0/init.mmf")

    # HMM parameters estimation using Viterbi followed by Baum-welch (EM) alg.
    all_phones = [line.rstrip() for line in open(phonelist)]

    if isdir("models/hinit")==False:
        mkdir("models/hinit/")

    if isdir("models/hrest")==False:
        mkdir("models/hrest/")

    # plots in one gaussian case
    if  enable_plot_hrest_likes :
        plt.figure()
        plt.title("Log-likelihood evolution for different phonemes")
        plt.xlabel("Iteration")
        plt.ylabel("Average Log-likelihood")

    n = 5  # Phonemes to plot

    for p in range(np.shape(all_phones)[0]):
        ph = all_phones[p]
        print("===============" + ph + "================\n")
        system(htk_bin_dir +"/HInit -T 000001 -A -H models/hmm_0/init.mmf -M models/hinit/ -I " + corpus_mlf + " -S " + "data/train.scp" + " -l "+ ph + " -o " + ph + " " + hmm_proto)
        cmd = f"{htk_bin_dir}"+ f"/HRest -A -T 000001 -H models/hmm_0/init.mmf -M models/hrest/ -I {corpus_mlf} -S data/train.scp -l {ph} models/hinit/{ph}"
        out = run_cmd_capture(cmd)
        print(out)
        if enable_plot_hrest_likes and p < n:
            likes = extract_likelihoods_from_text(out)
            X = np.arange(1, len(likes) + 1) # Iteration numbers
            plt.plot(X, likes, label=f'"{ph}"')


    if enable_plot_hrest_likes :
        plt.legend()
        plt.grid(True)
        plt.savefig("plots/hrest_likes.png") 
        #plt.show()

        
    # Making monophone mmf
    # load variance floor macro
    f=open("htk/scripts/lvf.hed","w")
    f.write("FV \"models/hmm_0/vFloors\"\n")
    f.close()

    if isdir("models/herest_0")==False:
        mkdir("models/herest_0")

    
    for i in range(nIte):
        if isdir("models/herest_" + str(i+1))==False:
            mkdir("models/herest_" + str(i+1))
    

    if step_hmm_gmm:

        system(htk_bin_dir + "/HHEd -d models/hrest/ -w models/herest_0/monophone_gmm.mmf htk/scripts/lvf.hed " + phonelist)

        # --- GMM expansion: start from a stable 1-mixture model ---
        stats_log_file_prefix = "stats_logs/stats_GMM_"

        # Do a couple of HERest passes (1-mixture) to stabilize
        for i in range(2):
            system(htk_bin_dir + "/HERest -A -T 0 -s " + stats_log_file_prefix + str(i) + ".log"
                   + " -I " + corpus_mlf
                   + " -S data/train.scp"
                   + " -H models/herest_" + str(i) + "/monophone_gmm.mmf"
                   + " -M models/herest_" + str(i+1)
                   + " " + phonelist)

        # --- Increase to 2 mixtures ---
        with open("./hhed.cnf","w") as f:
            f.write("MU 2 {*.state[2-4].mix}\n")

        system(htk_bin_dir + "/HHEd -A -H models/herest_" + str(i+1) + "/monophone_gmm.mmf ./hhed.cnf " + phonelist)

        # Re-estimate a few iterations at 2 mixtures
        for i in range(2, 6):
            system(htk_bin_dir + "/HERest -A -T 0 -s " + stats_log_file_prefix + str(i) + ".log -I " + corpus_mlf + " -S data/train.scp -H models/herest_" + str(i) + "/monophone_gmm.mmf -M models/herest_" + str(i+1) + " " + phonelist)

        # --- Increase to 4 mixtures ---
        with open("./hhed.cnf","w") as f:
            f.write("MU 4 {*.state[2-4].mix}\n")

        system(htk_bin_dir + "/HHEd -A -H models/herest_" + str(i+1) + "/monophone_gmm.mmf ./hhed.cnf " + phonelist)

        # Re-estimate remaining iterations at 4 mixtures
        for i in range(6, nIte):
            system(htk_bin_dir + "/HERest -A -T 0 -s " + stats_log_file_prefix + str(i) + ".log -I " + corpus_mlf + " -S data/train.scp -H models/herest_" + str(i) + "/monophone_gmm.mmf -M models/herest_" + str(i+1) + " " + phonelist)



        # This is the model do_test() will use
        system("cp models/herest_" + str(i+1) + "/monophone_gmm.mmf " + final_model_filename)

    else:
        system(htk_bin_dir + "/HHEd -d models/hrest/ -w models/herest_0/monophone.mmf htk/scripts/lvf.hed " + phonelist)
        stats_log_file_prefix = "stats_logs/stats_"

        # HMM parameter generation using embedded version of Baum-welch algorithm
        for i in range(nIte):
            system(htk_bin_dir + "/HERest -A -T 0 -s " + stats_log_file_prefix + str(i) + ".log -I " + corpus_mlf + " -S data/train.scp -H models/herest_" + str(i) + "/monophone.mmf -M models/herest_" + str(i+1) + " " + phonelist)

        system("cp models/herest_" + str(i+1) + "/monophone.mmf " + final_model_filename)

    if enable_plot_herest_likes :
        output_dir = "plots/1G_herest_likes.png" if not step_hmm_gmm else "plots/GMM_herest_likes.png"
        plt.figure()
        plt.title("Avg Log-likelihood evolution for different phonemes")
        plt.xlabel("Iteration")
        plt.ylabel("Average Log-likelihood")
        all_stats = pd.DataFrame()

        for i in range(nIte):
            stats = parse_herest_stats(stats_log_file_prefix + str(i) + ".log", i)
            all_stats = pd.concat([all_stats, stats], ignore_index=True)
        
        phonyms = all_stats['phoneme'].unique()        
        X = np.arange(nIte)
        random_phonemes = list(choice(phonyms) for _ in range(5))
        for ph in random_phonemes:
            ph_stats =[]
            for itr in X:
                avg_logprob = all_stats[(all_stats['phoneme'] == ph) & (all_stats['iteration'] == itr)]['avg_logprob'].values
                if len(avg_logprob) > 0:
                    ph_stats.append(avg_logprob[0])
                else:
                    ph_stats.append(np.nan)  # or some other placeholder for missing data
            plt.plot(X, ph_stats, label=f'"{ph}"')
        plt.legend()
        plt.grid(True)
        plt.savefig(output_dir)


    
############################################
def do_test():
    # convert grammar rules to decoding network
    system(htk_bin_dir + "/HParse -A " + grammar + " lm/wnet")
    # use unified final model
    system(htk_bin_dir + "/HVite -A -y rec -p " + str(wip) + " -a -m -T 1 -S data/test.scp -H " + "models/final_model.mmf" + " -i data/rec.mlf -w lm/wnet " + dict_filename + " " + phonelist)
    system(htk_bin_dir + "/HResults -A -X lab -s -t -f -I " + corpus_mlf + " " + phonelist + " data/rec.mlf")

##############################################

def add_noise(all_audio_filenames,audio_dir_noise,noise_filename,target_snr):
    if isdir(audio_dir_noise) is False:
        mkdir(audio_dir_noise)

    y_noise,sr_noise = librosa.load(noise_filename, sr=None)
    #all_ind_audio_filenames = [all_audio_filenames[index] for index in ind]

    for k in range(np.shape(all_audio_filenames)[0]):
        audio_filename_no_root = basename(all_audio_filenames[k])
        audio_basename = splitext(audio_filename_no_root)[0]
        
        y, sr = librosa.load(all_audio_filenames[k],sr=None)
        rms_y = math.sqrt(np.mean(y**2))

        noise_part = y_noise[range(np.shape(y)[0])]
        rms_noise = math.sqrt(np.mean(noise_part**2))
        target_rms_noise = np.sqrt((rms_y**2)/(10**(target_snr/10)))

        #current_snr = 10*np.log10((rms_y**2)/(rms_noise**2))
        #print("(initial) RMS_noise=%.2f, RMS_signal=%.2f, SNR = %.2f\n, RMS_noise_target=%.2f" % (rms_noise,rms_y,current_snr,target_rms_noise));
        
        while rms_noise>target_rms_noise :
            noise_part = 0.99*noise_part 
            rms_noise = math.sqrt(np.mean(noise_part**2))
            current_snr = 10*np.log10((rms_y**2)/(rms_noise**2))
            #print("RMS_noise=%.3f, RMS_signal=%.3f, SNR = %.3f\n" % (rms_noise,rms_y,current_snr));
 
        y_plus_noise = y + noise_part
        current_snr = 10*np.log10((rms_y**2)/(rms_noise**2))
        #print("(final) RMS_noise=%.2f, RMS_signal=%.2f, SNR = %.2f\n" % (rms_noise,rms_y,current_snr));
        sf.write(audio_dir_noise + '/'+ audio_basename + '.wav',y_plus_noise,sr)

############################################
def HTKWrite(fname, data, sampPeriod):
	nSamples = np.shape(data)[0]
	nFeatures = np.shape(data)[1]

	sampSize = nFeatures * 4
	paramKind = 9  # USER
	
	f = open(fname, 'wb')
	
	# Write header
	f.write(struct.pack('i', nSamples))
	f.write(struct.pack('i', sampPeriod))
	f.write(struct.pack('h', sampSize))
	f.write(struct.pack('h', paramKind))

	# Write data
	data.astype(float32).tofile(f)
	
	f.close()

############################################
def HTKRead(fname):
    f = open(fname, 'rb')
    
    nSamples = np.fromfile(f, 'i', 1, "")
    sampPeriod = np.fromfile(f, 'i', 1, "")  
    sampSize = np.fromfile(f, 'h', 1, "") 
    paramKind = np.fromfile(f, 'h',1, "") 

    nFeatures = sampSize/4

    # Read data
    data_vect  = np.fromfile(f,'f',nFeatures*nSamples,"") 
    data = data_vect.reshape((nSamples, nFeatures))
    f.close()
    
    return data

#######################

#########
# MAIN  #
#########
if __name__ == '__main__':

    # Split dataset into train and test set
    all_audio_filenames = glob.glob(audio_dir + '/*.wav')
    train_ind, test_ind = train_test_split(range(np.shape(all_audio_filenames)[0]),test_size=train_test_ratio, random_state=seed2)

    if step_add_noise_train | step_add_noise_test:
        print("Adding babble noise to clean audio ...\t")
        add_noise(all_audio_filenames,'data/wav16_noise',noise_filename,target_snr)
        print("Done\n")

    if step_extract_features:
        if step_add_noise_train:
            print("Extracting MFCC (noisy train set) ...\t")
            do_extract_mfcc(glob.glob('data/wav16_noise/*.wav'), train_ind, 'data/train.scp')
            print("Done\n");
        else: 
            print("Extracting MFCC (train set) ...\t")
            do_extract_mfcc(all_audio_filenames, train_ind, 'data/train.scp')
            print("Done\n")

        if step_add_noise_test:
            print("Extracting MFCC (noisy test set) ...\t")
            do_extract_mfcc(glob.glob('data/wav16_noise/*.wav'), test_ind, 'data/test.scp')
            print("Done\n")
        else:
            print("Extracting MFCC (test set) ...\t");
            do_extract_mfcc(all_audio_filenames, test_ind, 'data/test.scp')
            print("Done\n")
        
    if step_train:
        do_train()

    if step_test:
        do_test()

## END OF FILE
##############

    
