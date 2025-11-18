# Lab work - HMM-based phonetic decoding 
# T. Hueber - CNRS\\GIPSA-lab - 2019
# WINDOWS VERSION
########################################
from __future__ import print_function
import numpy as np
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
import sys
import subprocess
import shutil

# CONFIG
#########
htk_bin_dir = "htk\\bin\\win32\\" #HTK binaries
audio_dir = "data\\wav16"; # audio data
corpus_mlf = "data\\Thomas_lemonde_1_150_aligned.mlf"; #phonetic segmentation of audio data 

train_test_ratio=0.2 # train\\test data partioning
    
mfcc_config_file = "htk\\config\\mfcc.cnf"; # acoustic feature extraction 
phonelist = "data\\phonelist"; # HMM list (aka list of phonemes)
hmm_proto = "models\\proto"; # HMM topology 

nIte = 10; # number of iteration of the EM alggorithm (Baum-welch)

# decoding options (viterbi decoding)
dict_filename = "lm\\dict_phones";
grammar = "lm\\grammar_phones";
wip = -20; # model insertion penalty

# Make some noise! 
noise_filename = "data\\babble16.wav";
target_snr = +10.; # in dB (warning, should be a float)

# Steps
step_add_noise_train = 0
step_add_noise_test = 0
step_extract_features = 1;
step_train = 0
step_hmm_gmm = 0
step_test = 0

seed2 = 42 # for reproducibility

################
# SUBFUNCTIONS #
################
def do_extract_mfcc(all_audio_filenames, ind,target_scp_filename):
    if isdir("data\\mfcc\\") is False:
        mkdir("data\\mfcc\\")

    all_ind_audio_filenames = [all_audio_filenames[index] for index in ind]

    f = open(target_scp_filename,'w')
    for k in range(np.shape(all_ind_audio_filenames)[0]):
        audio_filename_no_root = basename(all_ind_audio_filenames[k])
        audio_basename = splitext(audio_filename_no_root)[0]
        f.write('data\\mfcc\\' + audio_basename + '.mfcc\n')

        system(htk_bin_dir + '\\HCopy.exe -C ' + mfcc_config_file + ' ' +  all_ind_audio_filenames[k] + ' ' + 'data\\mfcc\\' + audio_basename + '.mfcc');
        
    f.close()

############################################            
def do_train():
    # Computing variance floors
    print("Computing variance of all features (variance flooring)\n");
    if isdir("models\\hmm_0")==False:
        mkdir("models\\hmm_0"); 

    system(htk_bin_dir + "\\HCompV.exe -T 2 -f 0.01 -m -S " + "data\\train.scp" + " -M models\\hmm_0 -o models\\average.mmf " + hmm_proto);
    
    # Generating hmm template
    #system("head -n 1 " + hmm_proto + " > models\\hmm_0\\init.mmf");
    #system("cat models\\hmm_0\\vFloors >> models\\hmm_0\\init.mmf");
    f=open(hmm_proto,"r")
    data_proto = f.readline()
    f.close()
   
    f2 = open("models\\hmm_0\\vFloors")
    data_vFloors = f2.readlines()
    f2.close()

    f=open("models\\hmm_0\\init.mmf","w")
    f.write(data_proto)
    f.writelines(data_vFloors)
    f.close()

    #pdb.set_trace()
    

    # HMM parameters estimation using Viterbi followed by Baum-welch (EM) alg.
    all_phones = [line.rstrip() for line in open(phonelist)]
    
    if isdir("models\\hinit")==False:
        mkdir("models\\hinit\\");

    if isdir("models\\hrest")==False:
        mkdir("models\\hrest\\");

    for p in range(np.shape(all_phones)[0]):
        print("===============" + all_phones[p] + "================\n");
        #system(htk_bin_dir +"\\HInit.exe -T 000001 -A -H models\\hmm_0\\init.mmf -M models\\hinit\\ -I " + corpus_mlf + " -S " + "data\\train.scp" + " -l "+ all_phones[p] + " -o " + all_phones[p] + " " + hmm_proto)
        #system(htk_bin_dir + "\\HRest.exe -A -T 000001 -H models\\hmm_0\\init.mmf -M models\\hrest\\ -I " + corpus_mlf + " -S " + "data\\train.scp" + " -l " + all_phones[p]+ " models\\hinit\\" + all_phones[p])
        cmd_hinit = htk_bin_dir +"\\HInit.exe -T 000001 -A -H models\\hmm_0\\init.mmf -M models\\hinit\\ -I " + corpus_mlf + " -S " + "data\\train.scp" + " -l "+ all_phones[p] + " -o " + all_phones[p] + " " + hmm_proto
        subprocess.run(cmd_hinit)
        cmd_hrest = htk_bin_dir + "\\HRest.exe -A -T 000001 -H models\\hmm_0\\init.mmf -M models\\hrest\\ -I " + corpus_mlf + " -S " + "data\\train.scp" + " -l " + all_phones[p]+ " models\\hinit\\" + all_phones[p]
        subprocess.run(cmd_hrest)    
    
    # Making monophone mmf
    # load variance floor macro
    #f=open("htk\\scripts\\lvf.hed","w")
    #f.write("FV " + os.path.join("models", "hmm_0", "vFloors"))
    #f.close()
    #pdb.set_trace()
    if isdir("models\\herest_0")==False:
        mkdir("models\\herest_0")

    system(htk_bin_dir + "\\HHEd.exe -d models\\hrest\\ -w models\\herest_0\\monophone.mmf htk\\scripts\\lvf.hed " + phonelist)

    # HMM parameter generation using embedded version of Baum-welch algorithm
    for i in range(nIte):
        if isdir("models\\herest_" + str(i+1))==False:
            mkdir("models\\herest_" + str(i+1))
	
	    # embedded reestimation
        system(htk_bin_dir + "\\HERest.exe -A -I " + corpus_mlf + " -S " + "data\\train.scp" + " -H models\\herest_" + str(i) + "\\monophone.mmf -M models\\herest_" + str(i+1) + " " + phonelist);
        
    # Make a copy of last model parameters
    #system("cp models\\herest_" + str(i+1) + "\\monophone.mmf models\\herest_" + str(i+1) + "\\monophone_gmm.mmf")
    shutil.copy("models\\herest_" + str(i+1) + "\\monophone.mmf","models\\herest_" + str(i+1) + "\\monophone_gmm.mmf")
    if step_hmm_gmm:
        # Increase number of gaussians per state up to 2
        f = open(".\\hhed.cnf","w")
        f.write("MU %i {*.state[2-4].mix}\n" % 2)
        f.close()

        system(htk_bin_dir + "\\HHEd.exe -A -H models\\herest_" + str(i+1) + "\\monophone_gmm.mmf .\\hhed.cnf " + phonelist);
    
        # Re-estimate model parameters (let's do 5 iterations of EM)
        for r in range (5):
            system(htk_bin_dir + "\\HERest.exe -T 0 -S " + "data\\train.scp" + " -H models\\herest_" + str(i+1) + "\\monophone_gmm.mmf -I " + corpus_mlf + " " + phonelist)
        
            # ... up to 4
            f = open(".\\hhed.cnf","w")
            f.write("MU %i {*.state[2-4].mix}\n" % 4)
            f.close()

            system(htk_bin_dir + "\\HHEd.exe -A -H models\\herest_" + str(i+1) + "\\monophone_gmm.mmf hhed.cnf " + phonelist);

            # Again, we re-estimate model parameters (let's do 5 iterations of EM)
            for r in range (5):
                system(htk_bin_dir + "\\HERest.exe -A -T 0 -S " + "data\\train.scp" + " -H models\\herest_" + str(i+1) + "\\monophone_gmm.mmf -I " + corpus_mlf + " " + phonelist)    
    
############################################
def do_test():
    # convert grammar rules to decoding network
    system(htk_bin_dir + "HParse.exe -A " + grammar + " lm\\wnet")

    # phonetic decoding using Viterbi algorithm (Token Passing)
    system(htk_bin_dir + "HVite.exe -A -y rec -p " + str(wip) + " -m -T 1 -S " + "data\\test.scp" + " -H models\\herest_" + str(nIte) + "\\monophone_gmm.mmf -i data\\rec.mlf -w lm\\wnet " + dict_filename + " " + phonelist)

    # Calculate WER    
    system(htk_bin_dir + "HResults.exe -A -X lab -s -t -f -I " + corpus_mlf + " " + phonelist + " data\\rec.mlf")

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

        #current_snr = 10*np.log10((rms_y**2)\(rms_noise**2))
        #print("(initial) RMS_noise=%.2f, RMS_signal=%.2f, SNR = %.2f\n, RMS_noise_target=%.2f" % (rms_noise,rms_y,current_snr,target_rms_noise));
        
        while rms_noise>target_rms_noise :
            noise_part = 0.99*noise_part 
            rms_noise = math.sqrt(np.mean(noise_part**2))
            current_snr = 10*np.log10((rms_y**2)/(rms_noise**2))
            #print("RMS_noise=%.3f, RMS_signal=%.3f, SNR = %.3f\n" % (rms_noise,rms_y,current_snr));
 
        y_plus_noise = y + noise_part;
        current_snr = 10*np.log10((rms_y**2)/(rms_noise**2))
        #print("(final) RMS_noise=%.2f, RMS_signal=%.2f, SNR = %.2f\n" % (rms_noise,rms_y,current_snr));
        sf.write(audio_dir_noise + '\\'+ audio_basename + '.wav',y_plus_noise,sr);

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
    all_audio_filenames = glob.glob(audio_dir + '\\*.wav')
    train_ind, test_ind = train_test_split(range(np.shape(all_audio_filenames)[0]),test_size=train_test_ratio, random_state=seed2)

    if step_add_noise_train | step_add_noise_test:
        print("Adding babble noise to clean audio ...\t");
        add_noise(all_audio_filenames,'data\\wav16_noise',noise_filename,target_snr);
        print("Done\n");

    if step_extract_features:
        if step_add_noise_train:
            print("Extracting MFCC (noisy train set) ...\t");
            do_extract_mfcc(glob.glob('data\\wav16_noise\\*.wav'), train_ind, 'data\\train.scp');
            print("Done\n");
        else: 
            print("Extracting MFCC (train set) ...\t");
            do_extract_mfcc(all_audio_filenames, train_ind, 'data\\train.scp');
            print("Done\n");

        if step_add_noise_test:
            print("Extracting MFCC (noisy test set) ...\t");
            do_extract_mfcc(glob.glob('data\\wav16_noise\\*.wav'), test_ind, 'data\\test.scp');
            print("Done\n");
        else:
            print("Extracting MFCC (test set) ...\t");
            do_extract_mfcc(all_audio_filenames, test_ind, 'data\\test.scp');
            print("Done\n");
        
    if step_train:
        do_train();

    if step_test:
        do_test();

## END OF FILE
##############

    
