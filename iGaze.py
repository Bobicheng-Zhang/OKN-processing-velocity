#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 24 07:29:39 2022

@author: beauz
"""
# This file takes in preprocessed files, and generates cleaned gaze data, OKN-based and behavioral switches, and aggregate data files at the individual level.

import os
import pandas as pd
import numpy as np
import pickle as pk
import warnings
import matplotlib.pyplot as plt
import scipy.stats as stats

import tools.custom_tools_disparity as disparity_tools
import tools.general_tools as general
import csp_individual_threshold as csp_funks
import csp_gaps as csp_funks2

warnings.simplefilter(action='ignore', category=FutureWarning)  # suppress future warnings about df.append()
pd.options.mode.chained_assignment = None  # default='warn'

analysis_name = 'displacement'
# analysis_name = 'velocity'
plot_results = True
data_path = '/Users/beauz/pupil_dis/preprocessing'
output_path = '/Users/beauz/pupil_dis/perceptual_switches'
observers = [folder for folder in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, folder)) and len(folder) <= 3]

if analysis_name == 'velocity':
    all_obs_switches = {}
else:
    all_obs_df = pd.DataFrame()

same_switches = []
oppo_switches = []
all_sim_resps = []
for obs in observers:

    obs_path = os.path.join(data_path, obs)
    obs_output_path = os.path.join(output_path, obs)  # define an output path for perceptual switches

    if obs not in os.listdir(output_path):
        os.mkdir(os.path.join(output_path, obs))   # make a directory for switch-related results if it's not already there

    behavioral_filename = [f for f in os.listdir(obs_path) if 'csv' in f][0]
    behavioral_data = pd.read_csv(os.path.join(obs_path, behavioral_filename))
    
    events_filename = [f for f in os.listdir(obs_path) if '_e.asc' in f][0]
    samples_filename = [f for f in os.listdir(obs_path) if '_s.asc' in f][0]
    condition = behavioral_data['Condition'].values[0].astype(str)[0]
    cleaned_filename_this_obs = '%s_%s_%s' % (obs, condition, 'cleaned.xlsx')

    # if disparity_tools.check_data_entries(obs=obs, condition=condition, behavioral_data=behavioral_data) == 'exclude':
    #     continue

    # Get the time points (trial periods) for high= pass filter later
    [to_zero_intervals_ms, zero_mean_intervals_ms, high_pass_intervals_ms, trial_timestamps] = disparity_tools.custom_time_extraction(
        path=obs_path,
        events_filename=events_filename,
        behavioral_data=behavioral_data)

    reported_switches, ignored_inversions, proportion_keys_switch, reported_inversions, inversion_moments, proportion_keys_inversion, simulations = (
        disparity_tools.get_behavioral_switches(obs=obs, output_path=obs_output_path, condition=condition,
                                                behavioral_data=behavioral_data,
                                                trial_timestamps=trial_timestamps))

    if condition == '0':
        resp_sims = simulations[(simulations['Trial_Number'] <= 10) & (simulations['Simulated_Switch_RT'] > 0)]
        proportion_keys_sims = len(resp_sims) / len(simulations[simulations['Trial_Number'] <= 10])
    else:
        resp_sims = simulations[(simulations['Trial_Number'] >= 11) & (simulations['Simulated_Switch_RT'] > 0)]
        proportion_keys_sims = len(resp_sims) / len(simulations[simulations['Trial_Number'] >= 11])

    if proportion_keys_inversion < .5 or proportion_keys_sims < .5:
        continue
    
    # Clean gaze data by removing saccades and blinks with buffers; this also adds trial information to the eyelink data
    cleaned_gaze = disparity_tools.custom_gaze_cleaning(path=obs_path, obs=obs, condition=condition,
                                                        output_path=obs_output_path,
                                                        samples_filename=samples_filename,
                                                        high_pass_intervals_ms=high_pass_intervals_ms,
                                                        trial_sequence=trial_timestamps,
                                                        subfolder='plots_gaze_cleaning')

    # cleaned_gaze = disparity_tools.set_blinks_sacs_to_nan(path=obs_path, obs=obs, condition=condition, output_path=obs_output_path,
    #                                                       samples_filename=samples_filename, high_pass_intervals_ms=high_pass_intervals_ms,
    #                                                       trial_sequence=trial_timestamps, subfolder='plots_gaze_cleaning')

    # If we are using the displacement-based approach
    if analysis_name == 'displacement':
        okn_switches = disparity_tools.get_okn_switches(path=obs_path, obs=obs, condition=condition,
                                                        output_path=obs_output_path,
                                                        gaze_data=cleaned_gaze,
                                                        trial_sequence=trial_timestamps,
                                                        win_len_okn_ms=2000)
        
        ignored_inversions_df = pd.DataFrame(ignored_inversions)
        inversion_moments_df = pd.DataFrame(inversion_moments)

        cleaned_filename = '%s_%s_%s' % (obs, condition, 'cleaned.xlsx')
        with pd.ExcelWriter(os.path.join(obs_output_path, cleaned_filename)) as writer:
            trial_timestamps.to_excel(excel_writer=writer, sheet_name='Trial_TimeStamps', index=False)
            reported_switches.to_excel(excel_writer=writer, sheet_name='RS_Beh_Switches', index=False)
            ignored_inversions_df.to_excel(excel_writer=writer, sheet_name='RS_Inversions', index=False)
            reported_inversions.to_excel(excel_writer=writer, sheet_name='RI_Inversions', index=False)
            inversion_moments_df.to_excel(excel_writer=writer, sheet_name='All_Inversions', index=False)
            simulations.to_excel(writer, sheet_name='All_Simulated_Switches', index=False)

            okn_switches.to_excel(excel_writer=writer, sheet_name='OKN_Switches', index=False)
            # okn_percepts.to_excel(excel_writer=writer, sheet_name='okn_percepts', index=False)
            # okn_percept_durations.to_excel(excel_writer=writer, sheet_name='okn_percept_durations', index=False)

        if condition == '0':
            RS_beh_switches = reported_switches.query('Trial_Number % 2 != 0 & Trial_Number <= 10')
            RS_OKN_switches = okn_switches.query('Trial_Number % 2 != 0 & Trial_Number <= 10')
            RI_OKN_switches = okn_switches.query('Trial_Number % 2 != 0 & Trial_Number >= 11')
        else:
            RS_beh_switches = reported_switches.query('Trial_Number % 2 != 0 & Trial_Number >= 11')
            RS_OKN_switches = okn_switches.query('Trial_Number % 2 != 0 & Trial_Number >= 11')
            RI_OKN_switches = okn_switches.query('Trial_Number % 2 != 0 & Trial_Number <= 10')

        this_obs = pd.DataFrame({'Obs': obs,
                                 'RS_OKN_Switches': len(RS_OKN_switches),
                                 'RI_OKN_Switches': len(RI_OKN_switches),
                                 'RS_Beh_Switches': len(RS_beh_switches),
                                 'Prop_switches': proportion_keys_switch,
                                 'Prop_inversions': proportion_keys_inversion,
                                 'Prop_sims': proportion_keys_sims
                                 }, index=[obs])
        all_obs_df = pd.concat([all_obs_df, this_obs], axis=0)

        # get OKN switches surrounding behavioral switches
        same_switches_this_obs, oppo_switches_this_obs = (disparity_tools.find_nearby_okn_events
                                                          (trial_timestamps=trial_timestamps,
                                                           behavioral_switches=RS_beh_switches,
                                                           okn_switches=RS_OKN_switches))

    # If we are using the velocity-based approach
    else:
        # Run the Aleshin-inspired OKN switch coding ======== ======== ======== ======== ======== ======== ======== ========
        obs_pickle_filename = obs + '_switches.pkl'
        if obs_pickle_filename in os.listdir(obs_output_path):
            with open(os.path.join(obs_output_path, obs_pickle_filename), 'rb') as f:
                print('Pickle file already exists, skipping observer ' + obs)
                obs_result = pk.load(f)

        else:
            # Compute two separate velocity thresholds for spotaneous vs. simulated switches
            # spon_gaze = cleaned_gaze.query('Trial_Number % 2 != 0')
            # sim_gaze = cleaned_gaze.query('Trial_Number % 2 == 0')
            #
            # spontaneous_threshold = disparity_tools.compute_velocity_thresholds(spon_gaze, percentile=40)
            # simulated_threshold = disparity_tools.compute_velocity_thresholds(sim_gaze, percentile=40)

            obs_result = csp_funks.analyze_single_trial(gaze_data=cleaned_gaze, condition=condition,
                                                        # spontaneous_thresholds=spontaneous_threshold,
                                                        # simulated_threshold=simulated_threshold,
                                                        output_path=obs_output_path, subfolder='plots_velocity_switches')

            with open(os.path.join(obs_output_path, obs_pickle_filename), 'wb') as f:
                pk.dump(obs_result, f)

            # velocities = np.array([])
            # for trial in trial_timestamps['Trial_Number']:
            #     velocities = np.append(velocities, obs_result[trial]['switch_result']['velocity_data']['velocity_median'])

        # Plot from pickles files ======== ======== ======== ======== ======== ======== ======== ========
        RS_OKN_switches = []
        RS_OKN_percepts = []
        RS_sim_switches = []
        RS_sim_percepts = []
        RI_OKN_switches = []
        RI_OKN_percepts = []
        RI_sim_switches = []
        RI_sim_percepts = []
        RS_beh_switches = []
        RS_OKN_percepts = []

        for trial in range(1, 21):
            try:
                switches_this_trial = obs_result[trial]['switch_result']['switch_times']
                percepts_this_trial = obs_result[trial]['switch_result']['switch_percepts']
            except KeyError:
                print(f"Trial {trial} not found, skipping...")
                continue  # skip this trial
            except TypeError:
                print(f"No switches in {trial}, skipping...")
                continue  # skip this trial

            if len(switches_this_trial):
                if trial % 2 != 0:
                    if condition == '0' and trial <= 10:
                        RS_OKN_switches.extend(switches_this_trial)
                        RS_OKN_percepts.extend(percepts_this_trial)

                    if condition == '1' and trial >= 11:
                        RS_OKN_switches.extend(switches_this_trial)
                        RS_OKN_percepts.extend(percepts_this_trial)

                    if condition == '0' and trial >= 11:
                        RI_OKN_switches.extend(switches_this_trial)
                        RI_OKN_percepts.extend(percepts_this_trial)

                    if condition == '1' and trial <= 10:
                        RI_OKN_switches.extend(switches_this_trial)
                        RI_OKN_percepts.extend(percepts_this_trial)

        if condition == '0':
            RS_beh_switches = reported_switches.query('Trial_Number % 2 != 0 & Trial_Number <= 10')
        else:
            RS_beh_switches = reported_switches.query('Trial_Number % 2 != 0 & Trial_Number >= 11')

        all_obs_switches[obs] = {}
        all_obs_switches[obs]['RS_OKN_Switches'] = {'switch_times': RS_OKN_switches, 'switch_percepts': RS_OKN_percepts}
        all_obs_switches[obs]['RI_OKN_Switches'] = {'switch_times': RI_OKN_switches, 'switch_percepts': RI_OKN_percepts}
        all_obs_switches[obs]['Behavioral_Switches'] = {'switch_times': RS_beh_switches['Time_EyeLink']}

        # get OKN switches surrounding behavioral switches
        same_switches_this_obs, oppo_switches_this_obs = (disparity_tools.find_nearby_okn_events
                                                          (trial_timestamps=trial_timestamps,
                                                           behavioral_switches=RS_beh_switches,
                                                           okn_switches=all_obs_switches[obs]['RS_OKN_Switches']))

    same_switches += same_switches_this_obs
    oppo_switches += oppo_switches_this_obs

if plot_results:
    
    if analysis_name == 'displacement':
        corr_beh = stats.pearsonr(all_obs_df['RS_Beh_Switches'] / 450, all_obs_df['RS_OKN_Switches'] / 450)
        corr_okn = stats.pearsonr(all_obs_df['RS_OKN_Switches'] / 450, all_obs_df['RI_OKN_Switches'] / 450)
        all_obs_df.to_csv(os.path.join(output_path, 'all_observers_switch_aggregate.csv'))
        # filtered_df = all_obs_df.query('Prop_inversions > .5 and .5 > Prop_switches > 0 and Prop_sims > .5')

        x_values = (all_obs_df['RS_Beh_Switches']/450).to_list()
        y_values = (all_obs_df['RS_OKN_Switches']/450).to_list()
        z_values = (all_obs_df['RI_OKN_Switches']/450).to_list()
        # x_filtered = (filtered_df['RS_Beh_Switches']/450).to_list()
        # y_filtered = (filtered_df['RS_OKN_Switches']/450).to_list()
        # z_filtered = (filtered_df['RI_OKN_Switches']/450).to_list()

    else:

        x_values = []  # task-relevant spontaneous switch counts
        y_values = []  # simulated switch counts
        z_values = []  # task-irrelevant spontaneous switches
        observer_labels = []

        for obs, data in all_obs_switches.items():
            rs_okn_count = len(data['RS_OKN_Switches']['switch_times'])/450
            ri_okn_count = len(data['RI_OKN_Switches']['switch_times'])/450
            beh_count = len(data['Behavioral_Switches']['switch_times'])/450

            x_values.append(beh_count)
            y_values.append(rs_okn_count)
            z_values.append(ri_okn_count)
            observer_labels.append(obs)

    corr_beh = stats.pearsonr(x_values, y_values)
    corr_okn = stats.pearsonr(z_values, y_values)
    x1 = np.array(x_values)
    y1 = np.array(y_values)
    z1 = np.array(z_values)
    a1, b1 = np.polyfit(x1, y1, 1)
    a2, b2 = np.polyfit(z1, y1, 1)

    fig, ax = plt.subplots(figsize=(12, 6), ncols=2)
    ax[0].scatter(x_values, y_values, s=80, marker='o', fc='w', ec='k', lw=3)
    ax[0].plot(x1, a1 * x1 + b1, lw=3, c='k')
    ax[0].set_xlabel('Rate of Behavioral Switches', fontsize=20)
    ax[0].set_title('Pearson\'s R = ' + str(np.round(corr_beh[0], 2)) + ', p = ' + str(np.round(corr_beh[1], 4)), fontsize=20)

    ax[1].scatter(z_values, y_values, s=80, marker='o', fc='w', ec='k', lw=3)
    ax[1].plot(z1, a2 * z1 + b2, lw=3, c='k')
    ax[1].set_xlabel('Rate of Task-Irrelevant OKN Switches', fontsize=20)
    ax[1].set_title('Pearson\'s R = ' + str(np.round(corr_okn[0], 2)) + ', p = ' + str(np.round(corr_okn[1], 4)), fontsize=20)

    for i in range(2):
        ax[i].set_xticks(np.arange(0, 0.6, 0.1))
        ax[i].set_yticks(np.arange(0, 0.6, 0.1))
        ax[i].plot([0, 0.5], [0, 0.5], '--', lw=2, c='darkgrey')
        ax[i].set_ylabel('Rate of Task-Relevant OKN Switches', fontsize=20)
        disparity_tools.customize_subplots(ax[i], lw=3, size=24)

    plt.tight_layout()
    plt.rcParams["font.family"] = "Sans-serif"
    plt.rcParams["font.sans-serif"] = ["Myriad Pro"]
    plot_name = 'correlation_excluded_' + analysis_name + '.pdf'
    plt.savefig(os.path.join(output_path, plot_name))

    # Plot temporal alignment between behavioral switches and task-relevant OKN switches
    same_df = pd.DataFrame(same_switches, columns=['T_Diff'])
    oppo_df = pd.DataFrame(oppo_switches, columns=['T_Diff'])
    num_switches_total = len(same_switches) + len(oppo_switches)
    bin_edges = np.array(np.arange(-3000, 2001, 250))

    # Create histograms for both lists
    same_counts, _ = np.histogram(same_switches, bins=bin_edges)
    oppo_counts, _ = np.histogram(oppo_switches, bins=bin_edges)

    # Calculate bin centers for plotting
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    same_proportions = same_counts / num_switches_total
    oppo_proportions = oppo_counts / num_switches_total

    # Create the plot
    fig, bx = plt.subplots(figsize=(12, 8))

    # Plot the stacked bars
    bx.bar(bin_centers, same_proportions, width=200,
           fc='lightblue', ec='k', lw=2, alpha=0.8,
           label='Opposite direction')
    bx.bar(bin_centers, oppo_proportions, bottom=same_proportions, width=200,
           fc='lightcoral', ec='k', lw=2, alpha=0.8,
           label='Same direction as the key')

    bx.axvline(x=0, color='k', lw=4, ls='--', ymax=0.9)

    bx.set_xlim(-3100, 2100)
    bx.set_xticks([-3000, -2000, -1000, 0, 1000, 2000])
    bx.set_xticklabels(['-3s', '-2s', '-1s', 'Key', '+1s', '+2s'], fontsize=24)
    bx.set_yticks([0, 0.1, 0.2])
    bx.set_yticklabels(['0', '.1', '.2'], fontsize=24)

    bx.set_xlabel('Time relative to reported switch moment (s)', fontsize=24)
    bx.set_ylabel('Probability of an OKN-based switch', fontsize=24)
    bx.legend(frameon=False, fontsize=20)
    disparity_tools.customize_subplots(bx, lw=3, size=24)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'alignment_excluded_'+ analysis_name + '.pdf'))
