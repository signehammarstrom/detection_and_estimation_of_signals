#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import sys
import matplotlib.pyplot as plt

try:
    assert sys.version_info >= (3,0)
except AssertionError:
    print("This script requires python version 3.4.3 or higher")
    raise

Ts = 0.1
Trange = np.arange(-15, 15 + Ts, Ts) # +Ts to include 15 in rangel

######## Transmitted signal with unit energy #######
s1 = np.exp(-0.1 * Trange**2)
s2 = np.exp(-0.1 * Trange**2) * np.cos(Trange)
s1 = s1 / np.sqrt(np.sum(np.abs(s1)**2))
s2 = s2 / np.sqrt(np.sum(np.abs(s2)**2))

######## Plot of transmitted signals #########
plt.figure()
plt.plot(Trange, s1)
plt.savefig("s1_plot.png")

plt.figure()
plt.plot(Trange, s2)
plt.savefig("s2_plot.png")

####### Derivatives #########
dT_s1 = -0.2 * Trange * np.exp(-0.1 * Trange**2)
dT_s2 = dT_s1 * np.cos(Trange) - np.exp(-0.1 * Trange**2) * np.sin(Trange)
dT_s1 = dT_s1 / np.sqrt(np.sum(np.abs(s1)**2))
dT_s2 = dT_s2 / np.sqrt(np.sum(np.abs(s2)**2))

####### SNR ##########
snr_db = np.arange(-10, 11, 1)
sigma2 = 10 ** (-snr_db / 10)

####### CRB ##########
CRB1 = sigma2 / np.sum(dT_s1**2)
CRB2 = sigma2 / np.sum(dT_s2**2)
plt.figure()
plt.yscale('log')
plt.plot(snr_db, np.sqrt(CRB1), label="CRB s1")
plt.plot(snr_db, np.sqrt(CRB2), label="CRB s2")
plt.legend()
plt.savefig("CRB.png")

######## Monte Carlo simulation ##########
nr_MC_runs = 1000
delay_grid = np.arange(-5, 5 + 0.1, 0.1)
rmse1_lst = np.zeros(np.size(snr_db))
rmse2_lst = np.zeros(np.size(snr_db))

for sigma_idx, sigma in enumerate(sigma2): # Get estimation of T for different SNR
    error_s1 = []
    error_s2 = []
    for MC_run in range(nr_MC_runs):
        T = np.random.uniform(-5, 5)

        # Delayed transmitted signal
        s1_D = np.exp(-0.1 * (Trange - T)**2)
        s2_D =  np.exp(-0.1 * (Trange - T)**2) * np.cos(Trange - T)
        s1_D = s1_D / np.sqrt(np.sum(np.abs(s1)**2))
        s2_D = s2_D / np.sqrt(np.sum(np.abs(s2)**2))

        # Noise
        e = np.random.normal(0, np.sqrt(sigma), Trange.size)
        x1 = s1_D + e
        x2 = s2_D + e

        # Grid search
        correlation_s1 = []
        correlation_s2 = []
        for delay in delay_grid:
            s1_match = np.exp(-0.1 * (Trange - delay)**2)
            s2_match = np.exp(-0.1 * (Trange - delay)**2) * np.cos(Trange - delay)
            s1_match = s1_match / np.sqrt(np.sum(np.abs(s1)**2))
            s2_match = s2_match / np.sqrt(np.sum(np.abs(s2)**2))

            correlation_s1.append(np.dot(x1, s1_match))
            correlation_s2.append(np.dot(x2, s2_match))

        # ML estimate: T hat
        arg1 = np.argmax(correlation_s1)
        arg2 = np.argmax(correlation_s2)
        T1_hat = delay_grid[arg1]
        T2_hat = delay_grid[arg2]

        # Error
        error_s1.append((T - T1_hat)**2)
        error_s2.append((T - T2_hat)**2)

    # MSE
    mse1 = np.mean(error_s1)
    mse2 = np.mean(error_s2)

    # RMSE
    rmse1_lst[sigma_idx] = np.sqrt(mse1)
    rmse2_lst[sigma_idx] = np.sqrt(mse2)

###### Plot ########
plt.figure()
plt.yscale('log')
plt.plot(snr_db, rmse1_lst, label='RMSE s1')
plt.plot(snr_db, rmse2_lst, label='RMSE s2')
plt.plot(snr_db, np.sqrt(CRB1), label='sqrt(CRB) s1')
plt.plot(snr_db, np.sqrt(CRB2), label='sqrt(CRB) s2')
plt.legend()
plt.savefig("result.png")