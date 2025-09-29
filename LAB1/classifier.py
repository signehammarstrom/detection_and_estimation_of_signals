#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from SignalGenerator import SignalGenerator
import numpy as np
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm

try:
    assert sys.version_info >= (3,0)
except AssertionError:
    print("This script requires python version 3.4.3 or higher")
    raise


class Classifier():
    def __init__(self):
        self.sg = SignalGenerator()
        self.snr_list = range(-50, -10, 6)
        self.nr_notes = 12
        self.fs = 8820 # Hz
        self.pitch_mismatches = [0.975, 1.025]
        self.K = None

        self.melodies_lst = self.sg.melodies
        self.single_matrix = None
        self.three_matrix = None
        self.y_n = []
        self.j_hat = None
        self.m_hat = None
        self.alpha = None

        self.misclass_ratio = []

    def get_K(self, gen_melody):
        self.K = int(len(gen_melody)/self.nr_notes)

    def H_matrix_single_tone(self):
        self.single_matrix = np.empty([20, 12, self.K, 2])
        i = 0 # 2*10=20 hypotheses
        for alpha in self.pitch_mismatches:
            for melody in self.melodies_lst:
                j = 0 # 12 notes in every melody
                for note in melody:
                    note_freq = self.sg.note2frequency(note)
                    x = 2 * np.pi * alpha * note_freq/self.fs
                    note_matrix = np.empty([self.K, 2])
                    for k in range(self.K):
                        note_matrix[k, 0] = np.cos(x * k)
                        note_matrix[k, 1] = np.sin(x * k)
                    self.single_matrix[i, j] = note_matrix
                    j += 1
                i += 1
                    
    def H_matrix_three_tone(self):
        self.three_matrix = np.empty([20, 12, self.K, 6])
        i = 0
        for alpha in self.pitch_mismatches:
            for melody in self.melodies_lst:
                j = 0 # 12 notes in every melody
                for note in melody:
                    note_freq = self.sg.note2frequency(note)
                    x = 2 * np.pi * alpha * note_freq/self.fs
                    note_matrix = np.empty([self.K, 6])
                    for k in range(self.K):
                        note_matrix[k, 0] = np.cos(x * k)
                        note_matrix[k, 1] = np.sin(x * k)
                        note_matrix[k, 2] = np.cos(3 * x * k)
                        note_matrix[k, 3] = np.sin(3 * x * k)
                        note_matrix[k, 4] = np.cos(5 * x * k)
                        note_matrix[k, 5] = np.sin(5 * x * k)
                    self.three_matrix[i, j] = note_matrix
                    j += 1
                i += 1

    def split_melody(self, gen_melody):
        self.y_n = np.empty([self.nr_notes, self.K])
        for idx in range(self.nr_notes):
            self.y_n[idx] = gen_melody[idx * self.K : self.K * (idx + 1)]

    def single_tone_classifier(self, gen_melody):
        if self.single_matrix is None:  # Calculate H matrix only once
            self.H_matrix_single_tone()
        self.split_melody(gen_melody)
        self.classify(self.single_matrix, self.y_n)
        self.get_coefs(self.j_hat)

    def three_tone_classifier(self, gen_melody):
        if self.three_matrix is None: # Calculate H matrix only once
            self.H_matrix_three_tone()
        self.split_melody(gen_melody)
        self.classify(self.three_matrix, self.y_n)
        self.get_coefs(self.j_hat)

    def classify(self, H, y_n):
        max_sum = 0
        max_j = 0
        for j, H_j in enumerate(H):
            norm = 0.0
            for n, y in enumerate(y_n):
                norm += np.linalg.norm(np.transpose(H_j[n]) @ y)**2
            if norm > max_sum:
                max_sum = norm
                max_j = j
        self.j_hat = max_j

    def get_coefs(self, j_hat):
        if j_hat > 9:
            self.m_hat = j_hat - 10
            self.alpha = self.pitch_mismatches[1]
        else:
            self.m_hat = j_hat
            self.alpha = self.pitch_mismatches[0]

    def monte_carlo_sim(self, tone, classifier_type):
        self.misclass_ratio = []
        for snr in tqdm(cl.snr_list):
            nr_MC_runs = 0
            nr_misclass = 0
            while nr_misclass < 50:
                gen_melody, idx, mismatch = self.sg.generate_random_melody(snr, tone)  # generate a random melody, with SNR 100 dB
                if self.K is None:
                    self.get_K(gen_melody)

                if classifier_type == 1:
                    self.single_tone_classifier(gen_melody)
                elif classifier_type == 3:
                    self.three_tone_classifier(gen_melody)
                else:
                    raise KeyError("Classifier must be 1 or 3")

                if idx != self.m_hat or mismatch != self.alpha:
                    nr_misclass += 1
                
                nr_MC_runs += 1

                if nr_MC_runs > 7000:
                    break
            
            self.misclass_ratio.append(nr_misclass/nr_MC_runs)


if __name__ == "__main__":
    cl = Classifier()

    cl.monte_carlo_sim(1, 1)
    plt.plot(cl.snr_list, cl.misclass_ratio, label="1-Tone Classifier on 1-Tone Melody")
    print("Last misclassification ratio - Tone 1, Classifier 1: ", cl.misclass_ratio[-1])

    cl.monte_carlo_sim(1, 3)
    plt.plot(cl.snr_list, cl.misclass_ratio, label="3-Tone Classifier on 1-Tone Melody")
    print("Last misclassification ratio - Tone 1, Classifier 3: ", cl.misclass_ratio[-1])

    cl.monte_carlo_sim(3, 1)
    plt.plot(cl.snr_list, cl.misclass_ratio, label="1-Tone Classifier on 3-Tone Melody")
    print("Last misclassification ratio - Tone 3, Classifier 1: ", cl.misclass_ratio[-1])

    cl.monte_carlo_sim(3, 3)
    plt.plot(cl.snr_list, cl.misclass_ratio, label="3-Tone Classifier on 3-Tone Melody")
    print("Last misclassification ratio - Tone 3, Classifier 3: ", cl.misclass_ratio[-1])

    plt.legend()
    plt.ylabel("Misclassification error")
    plt.xlabel("SNR")
    plt.savefig("lab1_MC_test.png")
    plt.show()

