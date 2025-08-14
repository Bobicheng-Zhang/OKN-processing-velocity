#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 10:21:44 2025

@author: Beau Zhang
"""
import warnings
import os
import numpy as np
import pandas as pd  # dataframes reign supreme
import copy  # for deepcopy -- the only method of copying that didn't affect the og
import matplotlib.pyplot as plt

from . import general_tools
from scipy import optimize
import scipy.stats as st
from scipy.signal import savgol_filter
from scipy.stats import gaussian_kde

custom_tools_logger = general_tools.get_logger(__name__)
warnings.simplefilter(action='ignore', category=FutureWarning)  # suppress the df.append() warnings

def linear_function(x, a, b):
    return a * x + b


def sine_function(t, A, w, p, c):
    return A * np.sin(w * t + p) + c


def customize_subplots(subplot_object, lw, size):
    """
    Adds some very specific customized settings to plots such as color, font size, legends handles, etc. This function does not actually plot, just adds flair.
    Arguments:
        subplot_object: any Axes subplot object
        lw (numeric): line width
        size (numeric): font size

    Returns:
        subplot objects with the plot parameters changed
    """

    subplot_object.spines[['top', 'right']].set_visible(False)
    subplot_object.spines[['left', 'bottom']].set_linewidth(lw)
    subplot_object.xaxis.set_tick_params(width=lw)
    subplot_object.yaxis.set_tick_params(width=lw)
    subplot_object.tick_params(axis='both', which='major', labelsize=size)


def check_data_entries(obs, condition, behavioral_data):

    # Added on 2025-06-25 by BZ to skip files of observers who failed to do the task as instructed or simply did not switch for entire trials

    custom_tools_logger.info('Checking behavioral data file entries for ' + str(obs) + ' to determine whether to include...')

    rows_message = behavioral_data[behavioral_data['message'].notna()]
    index_switch_block = rows_message[rows_message['message'].str.contains('switch', case=False, na=False) &
                                      rows_message['message'].str.contains('block', case=False, na=False)].index[0]
    index_inversion_block = rows_message[rows_message['message'].str.contains('inversion', case=False, na=False) &
                                      rows_message['message'].str.contains('block', case=False, na=False)].index[0]

    behavioral_data['trial_number'] = behavioral_data['trial_number'].ffill()  # fill the trial number col so every row has a trial identifier

    if condition == '0':  # if this is the switches first condition
        switch_task_data = behavioral_data.query('trial_number <= 10')
        inversion_task_data = behavioral_data.query('trial_number >= 11')

    else:  # if this is the inversion first condition
        switch_task_data = behavioral_data.query('trial_number >= 11')
        inversion_task_data = behavioral_data.query('trial_number <= 10')

    RS_num_empty_trials = 0
    RI_num_empty_trials = 0
    exclusion_call = 'include'

    for trial in switch_task_data['trial_number']:

        data_this_trial = switch_task_data.query('trial_number == @trial')

        if len(data_this_trial['direction'].dropna()) == 0:  # if this trial has zero recorded key presses

            RS_num_empty_trials += 1

    for trial in inversion_task_data['trial_number']:

        data_this_trial = inversion_task_data.query('trial_number == @trial')

        if len(data_this_trial['inversion'].dropna()) == 0:  # if this trial has zero recorded key presses

            RI_num_empty_trials += 1

    if RS_num_empty_trials >= 1 or RI_num_empty_trials >= 1:

        exclusion_call = 'exclude'
        custom_tools_logger.info('Excluding observer ' + str(obs) + ' for having ' + str(RS_num_empty_trials+RI_num_empty_trials) + ' empty trials')

    return exclusion_call


def custom_time_extraction(path, events_filename, behavioral_data):
    """ Reads in data files from EyeLink .asc file and produces time intervals for further analysis.

    Arguments:
        path (string): absolute path to the folder where the event file and other related files are
        events_filename (string): list of strings specifying the name of the event asc file
        behavioral_data (Pandas DataFrame): trial event information written to .csv file during/at the end of the experiment.
        session (string): name of the condition

	Returns:
		to_zero_intervals_eyelink_ms (Nx2 list of numerical values): starting and ending time points to be set to zero
		zero_mean_intervals_eyelink_ms (empty here): N/A here
		high_pass_intervals_eyelink_ms (Nx2 list of numerical values): starting and ending time points to be filtered
		exp_seq_df (Pandas DataFrame): a df with 7 columns:
		    exp_time_stamp (numeric): from PsychoPy, time in seconds that each trial started at
		    block_type (str): report or ignore
		    trial_number (numeric): trial mark for each block (1-10)
		    participant (str): probably doesn't matter but can't hurt to keep
		    frameRate (numeric): probably doesn't matter but can't hurt to keep
		    trial_start_eyelink (numeric): time in ms that each trial started at
		    trial_end_eyelink (numeric): time in ms that each trial ended at

	# Credit to https://github.com/djangraw/ParseEyeLinkAscFiles for original function
	# Modified 10/26/22 by BZ -- edited output dataframes; changed indentation to tab
	# Modified 11/09/22 by BZ -- input event_filename changed to path; the function should now be able to read multiple files in directed path
	# Modified 11/22/22 by BZ -- input changed to _e.asc from edf2asc instead of single asc files from manual use of the executable converter; removed
	unnecessary dataframes from return; updated msg_df; added lines to find new messages (modified in Nov 18, tested in Nov 21, test data: BZ) from asc files
	# Modified 11/23/22 by BZ -- adding steps to create a separate gaze df
	"""

    # custom_tools_logger.info('Starting custom time extraction for ' + filename_root + '...')
    # custom_tools_logger.info('Reading events for ' + filename_root)

    ## Part 1: parse events from raw asc file
    # filename = [f for f in events_filename if session[0] in f][0]
    if '_e.asc' not in events_filename:
        events_filename = events_filename + '_e.asc'
    f1 = open(os.path.join(path, events_filename), 'r')
    raw_events_ar = f1.read().splitlines(True)  # split into lines
    raw_events_ar = list(filter(None, raw_events_ar))  # remove emptys
    raw_events_ar = np.array(raw_events_ar)  # convert to np array for simpler indexing
    f1.close()

    # Separate lines into samples and messages
    n_lines_events = len(raw_events_ar)
    line_type = np.array(['OTHER'] * n_lines_events, dtype='object')
    for a in range(n_lines_events):
        if len(raw_events_ar[a]) < 3:
            line_type[a] = 'EMPTY'
        elif raw_events_ar[a].startswith('*') or raw_events_ar[a].startswith('>>>>>'):
            line_type[a] = 'COMMENT'
        else:
            line_type[a] = raw_events_ar[a].split()[0]
            if 'START' in raw_events_ar[a]:
                recording_start = raw_events_ar[a].split()  # a list made from the line at which recording started
            elif 'END' in raw_events_ar[a]:
                recording_end = raw_events_ar[a].split()  # a list made from the line at which recording ended

    recording_start_eyelink = pd.to_numeric(recording_start[1])  # time from EyeLink when recording started
    recording_end_eyelink = pd.to_numeric(recording_end[1])  # time from EyeLink when recording ended

    i_msg = np.nonzero(line_type == 'MSG')[0]
    t_msg = []
    txt_msg = []

    for b in range(len(i_msg)):
        info = raw_events_ar[i_msg[b]].split()  # separate MSG prefix and timestamp from rest of message
        t_msg.append(int(info[1]))  # extract info
        txt_msg.append(' '.join(info[2:]))

    # Get the time stamps for beginning and end of each trial
    msg_df = pd.DataFrame({'Time': t_msg, 'Text': txt_msg})
    trial_seq_df = behavioral_data.query('message == "trial started"')
    cols_to_keep = ['exp_time_stamp', 'trial_number']  # exp_time_stamp is a accumulating timer from PsychoPy
    cols_to_add = ['Trial_Start_EyeLink', 'Trial_End_EyeLink']
    exp_seq_df = trial_seq_df[cols_to_keep]  # add EyeLink time to the time stamps
    exp_seq_df.columns = ['Exp_TimeStamp', 'Trial_Number']  # rename the columns for consistency

    trial_seq_eyelink = pd.DataFrame()
    trial_start_eyelink = []  # initiate the EyeLink start time of each trial
    trial_end_eyelink = []

    for c in msg_df.iloc:
        if 'trial' in c['Text']:
            if 'started' in c['Text']:
                trial_start_eyelink += [c['Time']]

            elif 'ended' in c['Text']:
                trial_end_eyelink += [c['Time']]

    trial_seq_eyelink = trial_seq_eyelink.assign(T_Start=trial_start_eyelink, T_End=trial_end_eyelink)
    trial_seq_eyelink = trial_seq_eyelink.set_index(exp_seq_df.index)
    exp_seq_df[cols_to_add] = trial_seq_eyelink

    ## Part 2: get the behavioral data, match time stamps, and return them in the same format as before
    custom_tools_logger.info('Matching time stamps between the ASCII and the CSV file...')

    # #### ~~~~**** UNIT DIFF!!!! S ≠ MS ****~~~~ ####
    # t_diff_asc_csv = trial_start_asc[0][0] - trial_start_csv[0] * 1000  # ms in asc subtracting ms converted from csv
    # trial_start_csv_eyelink_ms = [e * 1000 + t_diff_asc_csv for e in trial_start_csv]
    # # trial_end_csv_eyelink_ms = [trial_start_csv_eyelink_ms[e] + 60000 for e in range(len(trial_start_csv_eyelink_ms))]  # trial ends 60 seconds after start
    # trial_end_csv_eyelink_ms = [trial_start_csv_eyelink_ms]

    to_zero_intervals_eyelink_ms = []  # from recording start to start of block (trial) 1
    zero_mean_intervals_eyelink_ms = []  # don't care about this for now, leave it empty probably
    high_pass_intervals_eyelink_ms = []  # band pass area

    # to_zero_intervals_eyelink_ms += [[recording_start_asc, trial_start_csv_eyelink_ms[0]]]  # the latter needs to be set to eyelink time
    # high_pass_intervals_eyelink_ms += [[trial_start_csv_eyelink_ms[0], trial_end_csv_eyelink_ms[0]]]  # manually add trial 1 of block 1
    # in the above lists, the interval is between the 0th and 1st item
    #
    # for f in range(1, len(trial_start_csv_eyelink_ms)):  # exclude first trial b/c there was no trial end to compare
    #     to_zero_intervals_eyelink_ms += [[trial_end_csv_eyelink_ms[f - 1], trial_start_csv_eyelink_ms[f]]]
    #     high_pass_intervals_eyelink_ms += [[trial_start_csv_eyelink_ms[f], trial_end_csv_eyelink_ms[f]]]

    to_zero_intervals_eyelink_ms += [[recording_start_eyelink, exp_seq_df.iloc[0]['Trial_Start_EyeLink']]]  # add the wait time before the very first trial

    for d in range(len(exp_seq_df)):
        # block_trial_info += [exp_seq_df.iloc[d]['block_type'] + '_' + str(int(exp_seq_df.iloc[d]['trial_number']))]

        if d == len(exp_seq_df) - 1:  # if it's the very last trial

            to_zero_intervals_eyelink_ms += [[exp_seq_df.iloc[d]['Trial_End_EyeLink'], recording_end_eyelink]]  # add time after the end of the last trial

        else:
            to_zero_intervals_eyelink_ms += [[exp_seq_df.iloc[d]['Trial_End_EyeLink'], exp_seq_df.iloc[d + 1]['Trial_Start_EyeLink']]]

        high_pass_intervals_eyelink_ms += [[exp_seq_df.iloc[d]['Trial_Start_EyeLink'], exp_seq_df.iloc[d]['Trial_End_EyeLink']]]

    # exp_seq_df = exp_seq_df.assign(trial_label=block_trial_info)
    # to_zero_intervals_eyelink_ms += [[trial_end_csv_eyelink_ms[-1], recording_end_asc]]  # also add the last bit of time after the last trial ended
    to_zero_intervals_eyelink_ms.sort()
    zero_mean_intervals_eyelink_ms.sort()
    high_pass_intervals_eyelink_ms.sort()

    ## Retain a list of all the time points at which shape was changed on screen
    inverted_times_df = behavioral_data[behavioral_data['inversion_status'] == 'inverted'][['orientation', 'inversion_time']]
    invert_times_eyelink_ms = []

    # for index in range(len(trial_seq_df)):
    #
    #     current_trial_start_loc = trial_seq_df.iloc[index].name
    #
    #     if index < 9:
    #
    #         current_trial_end_loc = trial_seq_df.iloc[index + 1].name
    #         shifts_this_trial = shifted_times_df.loc[current_trial_start_loc:current_trial_end_loc]
    #
    #     if index == 9:
    #
    #         shifts_this_trial = shifted_times_df.loc[current_trial_start_loc:]
    #
    #     shift_times_eyelink_ms += [high_pass_intervals_eyelink_ms[index][0] + x * 1000 for x in shifts_this_trial['shift_time']]

    custom_tools_logger.info('Custom time extraction complete for observer ' + path.split('/')[-1])

    return [to_zero_intervals_eyelink_ms, zero_mean_intervals_eyelink_ms, high_pass_intervals_eyelink_ms, exp_seq_df]


def custom_gaze_cleaning(path, obs, condition, output_path, samples_filename, high_pass_intervals_ms, trial_sequence, subfolder):
    """
	Reads in the raw sample Eyelink file, cleaned saccades and blinks to produce a cleaned dataframe for collated gaze positions. This function first averages
	horizontal gaze position between the eyes, and collates time so that there is no displacement in time. Then based on the cleaned saccades from
	eye_processing_tools.get_saccades() and interpolated blinks from eye_processing_tools.get_blinks_and_missing_data(), samples within 20 milliseconds
	of a saccade or 50 milliseconds of a blink are removed. Lastly, any displacement as a result of removing buffered saccades and blinks is collated such that
	the corresponding points in Eyelink time and horizontal positions were connected.

	Arguments:
	    path (string): absolute path to the folder where the event file and other related files are
	    obs (string): observer/participant number; note that this is almost never a float
	    condition (string): in the disparity experiments in 2025, condition is either 0 (report switches first) or 1 (report inversions first)
	    output_path (string): absolute path to the folder where any data output is stored
	    obs (string): string identifier for observer
	    samples_filename (string): string specifying the name of the samples asc file
	    high_pass_intervals_ms (list): periods to apply band pass filter to
	    trial_sequence (Pandas DataFrame): a df with block and trial order and number; both PsychoPy and Eyelink times are also included as separate columns
	    session (string): string specifying the order in which a given observer participated in the experiment conditions
	    subfolder (string): name of the subfolder where plots are saved for sanity checks

	Returns:
	    collated_gaze_df (Pandas DataFrame): cleaned gaze data. Gaze positions from sample files were first filtered to only include data points within the high
	pass intervals (i.e. actual trials). Both horizontal and vertical gaze positions were averaged between the eyes. Then, any sample that was 20 ms or less
	away from a saccade, or 50 ms or less away from a blink was excluded.
            Time (numeric): EyeLink time in ms during the band pass periods
            Avg_X (numeric): raw horizontal gaze positions averaged between the eyes
            Avg_Y (numeric): raw vertical gaze positions averaged between the eyes
            Collated_Time (numeric): continuous time in ms after removing displacements
            Trial_Number (numeric): trial mark for each block (1-10)
            Collated_X (numeric): horizontal gaze positions after removing displacements

    blink_by_trial_df (Pandas DataFrame): blink data filtered and separated by trial so that blinks outside the trials are excluded. Note that the trial labels
    in this df are accurate, but they are derived from uncollated times, meaning that later on when we are dealing with averaging gaze displacement in blink
    buffer windows, we need to be careful and match the times.
        T_Start (numeric): EyeLink time in ms at which each blink starts
        T_End (numeric): EyeLink time in ms at which each blink ends
        Trial_Label (string): trial locator for blinks, in the form of 'condition_trial', same as all other trial labels

	"""

    custom_tools_logger.info('Cleaning gaze for observer ' + obs + '...')

    output_dir = os.path.join(output_path, subfolder)
    if subfolder not in os.listdir(output_path):
        os.mkdir(output_dir)

    cleaned_filename = obs + '_cleaned_gaze.csv'
    if cleaned_filename in os.listdir(output_path):

        cleaned_gaze = pd.read_csv(os.path.join(output_path, cleaned_filename))
        custom_tools_logger.info('cleaned gaze output found in directory! skipping this step...')

        return cleaned_gaze

    else:
        # Get file names
        events_path = os.path.join(path, 'events')
        saccades_filename = [file for file in os.listdir(events_path) if 'saccades' in file and obs in file][0]
        blinks_filename = [file for file in os.listdir(events_path) if 'blinks' in file and obs in file][0]

        # Keep only the valid samples in band pass periods
        raw_samples_cols = ['Time', 'LX', 'LY', 'LPupil', 'RX', 'RY', 'RPupil', 'dots']  # nothing important in dots
        raw_samples_df = pd.read_csv(os.path.join(path, samples_filename), header=None, delim_whitespace=True)
        raw_samples_df.columns = raw_samples_cols
        raw_samples_dict = raw_samples_df.to_dict('records')  # convert to a list of dicts
        valid_samples_dict = [g for g in raw_samples_dict if g['LX'] != '.' and g['RX'] != '.']  # and keep valid data

        high_pass_samples_dict = []
        for sample in range(len(valid_samples_dict)):

            for interval in high_pass_intervals_ms:

                if interval[0] <= valid_samples_dict[sample]['Time'] <= interval[1]:  # restrict samples to band pass periods

                    high_pass_samples_dict += [valid_samples_dict[sample]]

        saccades_ar = np.load(os.path.join(events_path, saccades_filename), allow_pickle=True)
        blinks_ar = np.load(os.path.join(events_path, blinks_filename), allow_pickle=True)
        binocular_saccades_ar = [saccades_ar[i] for i in range(len(saccades_ar)) if 'start_end_time_ms_binocular' in saccades_ar[i]]
        buffered_saccades_ar = copy.deepcopy(binocular_saccades_ar)  # so far deepcopy seems to be the only solution
        buffered_blinks_ar = copy.deepcopy(blinks_ar)

        ## Add buffers to saccades and blinks
        buffer_from_saccade_ms = 20
        buffer_from_blink_ms = 50
        for j in range(len(buffered_saccades_ar)):
            buffered_saccades_ar[j]['start_end_time_ms_binocular'][0] -= buffer_from_saccade_ms
            buffered_saccades_ar[j]['start_end_time_ms_binocular'][1] += buffer_from_saccade_ms

        for k in range(len(buffered_blinks_ar)):
            buffered_blinks_ar[k][0] -= buffer_from_blink_ms
            buffered_blinks_ar[k][1] += buffer_from_blink_ms

        high_passed_samples_df = pd.DataFrame(high_pass_samples_dict)  # convert dicts back to df
        high_passed_samples_df[raw_samples_cols[0:6]] = high_passed_samples_df[raw_samples_cols[0:6]].apply(pd.to_numeric)  # convert to numeric just to be safe

        ## Remove buffered saccades and blinks from averaged gaze data =========================================================================================
        avg_gaze_df = pd.DataFrame()  # average gaze between the eyes in a new df
        avg_gaze_df['Time'] = high_passed_samples_df['Time']
        avg_gaze_df['Avg_X'] = high_passed_samples_df[['LX', 'RX']].mean(axis=1)
        avg_gaze_df['Avg_Y'] = high_passed_samples_df[['LY', 'RY']].mean(axis=1)

        rows_to_drop = pd.DataFrame()
        for buffer in buffered_saccades_ar:
            # note that the first time point of each saccade (and blinks below) is kept for later collation, so it's not dropped here
            around_this_saccade = avg_gaze_df[(avg_gaze_df['Time'] > buffer['start_end_time_ms_binocular'][0])
                                              & (avg_gaze_df['Time'] <= buffer['start_end_time_ms_binocular'][1])]
            rows_to_drop = pd.concat([rows_to_drop, around_this_saccade], axis=0)

        for buffer in buffered_blinks_ar:
            around_this_blink = avg_gaze_df[(avg_gaze_df['Time'] > buffer[0])
                                            & (avg_gaze_df['Time'] <= buffer[1])]
            rows_to_drop = pd.concat([rows_to_drop, around_this_blink], axis=0)  # find rows with time within the buffer range of blinks
            
        avg_gaze_df = avg_gaze_df.drop(rows_to_drop.index)  # drop'em!

        ## Organize output for gaze, saccades and blink that also retain trial info ============================================================================
        gaze_by_trial_df = pd.DataFrame()  # make a new df for gaze
        saccades_df = pd.DataFrame()  # make saccades (unbuffered) into df so that trial information is easier to recall later
        saccades_start_time = []
        saccades_end_time = []

        for sac in binocular_saccades_ar:
            saccades_start_time += [sac['start_end_time_ms_binocular'][0]]
            saccades_end_time += [sac['start_end_time_ms_binocular'][1]]

        # saccades_df = saccades_df.assign(T_Start=saccades_start_time, T_End=saccades_end_time)

        ## Collate gaze signals across the dropped displacements ===============================================================================================
        # 2025-07-25 currently the collated time is not needed any more as only the original time is needed for spline interpretation (cf. Aleshin et al., 2019)
        # 2025-07-28 fitness for spline interpolation aside, the generation of new time is now done on a per-trial basis as it should have been
        diff_all_trials = pd.DataFrame()
        saccade_gaps_df = pd.DataFrame()
        for seq in trial_sequence.index:
            trial_number = trial_sequence.loc[seq, 'Trial_Number']
            gaze_this_trial = avg_gaze_df[(avg_gaze_df['Time'] >= trial_sequence.loc[seq, 'Trial_Start_EyeLink'])
                                          & (avg_gaze_df['Time'] <= trial_sequence.loc[seq, 'Trial_End_EyeLink'])]

            if len(gaze_this_trial):

                new_times_ms = np.arange(gaze_this_trial.iloc[0]['Time'], gaze_this_trial.iloc[0]['Time'] + 2 * len(gaze_this_trial), 2)
                gaze_this_trial = gaze_this_trial.assign(Trial_Number=trial_number)
                gaze_this_trial = gaze_this_trial.assign(Collated_Time=new_times_ms)
                gaze_by_trial_df = pd.concat([gaze_by_trial_df, gaze_this_trial], axis=0)

                diff_this_trial = gaze_this_trial[['Time', 'Avg_X']].diff()  # get the listwise difference for every row
                diff_this_trial[['Trial_Number', 'Collated_Time']] = gaze_this_trial[['Trial_Number', 'Collated_Time']]
                # this allows us to match time points between the diff df and the avg df
                diff_all_trials = pd.concat([diff_all_trials, diff_this_trial], axis=0)

        displacement_threshold = np.percentile(abs(diff_all_trials['Avg_X'].dropna()), 99)  # get a displacement threshold from all gaze data
        saccade_gaps_df = diff_all_trials[diff_all_trials['Avg_X'].abs() > displacement_threshold]  # find gaps where saccades used to be

        # first_point_to_collate_ms = saccade_gaps_this_trial.iloc[0]['Collated_Time']  # to save the first smooth pursuit segment?
        # collated_gaze_df = gaze_by_trial_df[gaze_by_trial_df['Collated_Time'] < first_point_to_collate_ms]
        # collated_gaze_df = collated_gaze_df.assign(Collated_X=collated_gaze_df.loc[:, 'Avg_X'])  # check this to see if it is the same

        custom_tools_logger.info('Now collating gaze (removing gaze displacements)...')
        # TWO tricky things here:
        # 1) diff() returns ONLY row-wise differences such that diff row (n) = og row (n) - og row (n-1)
        # 2) adding/subtracting this difference affects the subsequent gaze positions; sign of the cumulative difference is not indicative of directionality
        collated_gaze_df = pd.DataFrame()
        # trial_start_collated = []
        for trial in saccade_gaps_df['Trial_Number'].unique():

            gaze_this_trial = gaze_by_trial_df[gaze_by_trial_df['Trial_Number'] == trial]
            gaps_this_trial = saccade_gaps_df[saccade_gaps_df['Trial_Number'] == trial]
            # trial_start_collated += [gaze_this_trial.iloc[0]['Collated_Time']]  # save collated time and add to sequence df later

            for diff in range(len(gaps_this_trial)):
            # the basic idea here is that for every gap, a cumulative difference between the start of the current gap and the very first point is computed
            # for every gap, that cumulative difference is subtracted fro`m the first point of the gap

                cumulative_diff = gaps_this_trial.iloc[0:(diff+1)]['Avg_X'].sum()  # this difference is useless beyond the 5th iteration
                # this should be the cumulative difference in time and x position up to and including the current gap in this loop

                if diff == len(gaps_this_trial) - 1:  # if it's the very last gap
                    place_holder_this_trial = gaze_this_trial[gaze_this_trial['Collated_Time'] >= gaps_this_trial.iloc[diff]['Collated_Time']]

                else:
                    place_holder_this_trial = gaze_this_trial[(gaze_this_trial['Collated_Time'] >= gaps_this_trial.iloc[diff]['Collated_Time'])
                                                            & (gaze_this_trial['Collated_Time'] < gaps_this_trial.iloc[diff + 1]['Collated_Time'])]

                place_holder_this_trial = place_holder_this_trial.assign(
                    Collated_X=place_holder_this_trial['Avg_X'] - cumulative_diff)  # subtract the difference

                if max(abs(place_holder_this_trial['Collated_X'].diff())) >= 2:  # mini sanity check
                    # custom_tools_logger.info("A seemingly larger gaze displacement was found -- this may indicate an error during collation!")
                    custom_tools_logger.info(f"Large displacement found - Trial: {trial}, Gap index: {diff}")
                    custom_tools_logger.info(f"Cumulative diff: {cumulative_diff}")
                    custom_tools_logger.info(f"Segment time range: {place_holder_this_trial['Collated_Time'].min()} - {place_holder_this_trial['Collated_Time'].max()}")

                collated_gaze_df = pd.concat([collated_gaze_df, place_holder_this_trial], axis=0)

        if collated_gaze_df['Collated_Time'].duplicated().any():
            custom_tools_logger.warning("Duplicate Collated_Time values found!")
            
        velocity_all_trials = []
        custom_tools_logger.info('Saving plots for comparison...')
        for trial in trial_sequence['Trial_Number'].unique():

            gaze_this_trial = collated_gaze_df[collated_gaze_df['Trial_Number'] == trial]
            this_part = gaze_this_trial.head(round(len(gaze_this_trial) * 1 / 4))

            velocity_this_trial = compute_velocity_from_smoothed_positions(gaze_this_trial)  # get instantenous velocity on a per-trial basis

            if len(velocity_this_trial) > 1:
                velocity_all_trials += list(velocity_this_trial)

            fig_name = '%s_%s_%s' % (obs, trial, 'gaze.pdf')
            # if fig_name in os.listdir(output_dir):  # if plots already exist
            #     continue

            fig, gaze_this_trial = plt.subplots(figsize=(27, 12), nrows=3)

            gaze_this_trial[0].plot(this_part['Time'], this_part['Avg_X'], c='k')
            gaze_this_trial[1].plot(this_part['Collated_Time'], this_part['Collated_X'], c='k')
            gaze_this_trial[2].plot(this_part['Time'], this_part['Avg_Y'], c='k')

            gaze_this_trial[0].set_title('Uncollated Gaze', fontsize=20)
            gaze_this_trial[1].set_title('Collated Gaze', fontsize=20)
            gaze_this_trial[2].set_title('Vertical Gaze', fontsize=20)

            for n in range(0, 3):
                gaze_this_trial[n].set_xlabel('Time', fontsize=18)
                gaze_this_trial[n].set_ylabel('Gaze', fontsize=18)
                customize_subplots(gaze_this_trial[n], lw=3, size=24)

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, fig_name), dpi=100, bbox_inches='tight')
            plt.close()

        collated_gaze_df = collated_gaze_df.assign(Velocity=velocity_all_trials)
        collated_gaze_df.to_csv(os.path.join(output_path, cleaned_filename), index=False)

        custom_tools_logger.info('Gaze collation complete for observer ' + str(obs))

    return collated_gaze_df


def get_behavioral_switches(obs, output_path, behavioral_data, condition, trial_timestamps):
    """
    Reads in a raw df from behavioral csv file, clean it and extract perceptual switches from it. This function also matches time stamps between the asc file
    and the csv file so each switch in the returned df will also have an EyeLink-compatible time stamp.
    Args:
        obs (str): observer/participant number
        output_path (string): path to which the final Excel file with all cleaned behavioral data will be saved
        behavioral_data (Pandas DataFrame): raw behavioral data file that is read in iGaze prior to this
        condition (string): condition 0 = switches first, inversions second; condition 1 = inversions first, switches second
        trial_timestamps (Pandas DataFrame): cleaned data structure that has logged, in order, the start and time from both PsychoPy and EyeLink of each trial

    Returns:
        switches_df (Pandas DataFrame): all switches derived from key presses in the report condition.
            Time (numeric): time in seconds as from PsychoPy
            To_Percept (string): the reported percept immediately after a switch; this could be either a or d in testing, but it should also get the switches
            from left and right keys
            Trial_Number (string): condition name and trial number
        percepts_df (Pandas DataFrame): all percepts derived from switches mainly for plotting.
        percept_durations_df (Pandas DataFrame): percept durations in seconds organized by trial number 
    """
    custom_tools_logger.info('Getting behavioral switches for observer ' + str(obs))

    rows_message = behavioral_data[behavioral_data['message'].notna()]
    index_switch_block = rows_message[rows_message['message'].str.contains('switch', case=False, na=False) &
                                      rows_message['message'].str.contains('block', case=False, na=False)].index[0]
    index_inversion_block = rows_message[rows_message['message'].str.contains('inversion', case=False, na=False) &
                                      rows_message['message'].str.contains('block', case=False, na=False)].index[0]

    behavioral_data['Trial_Number'] = behavioral_data['trial_number'].ffill()  # fill the trial number col so every row has a trial identifier
    
    if condition == '0':  # if this is the switches first condition
        switch_task_data = behavioral_data.loc[index_switch_block:index_inversion_block]
        switch_trial_timestamps = trial_timestamps[:10]
        inversion_task_data = behavioral_data.loc[index_inversion_block:]
        inversion_trial_timestamps = trial_timestamps[10:]
        
    else:  # if this is the inversion first condition
        switch_task_data = behavioral_data.loc[index_switch_block:]
        switch_trial_timestamps = trial_timestamps[10:]
        inversion_task_data = behavioral_data.loc[index_inversion_block:index_switch_block]
        inversion_trial_timestamps = trial_timestamps[:10]

    ## Extract reported perceptual switches during the switch task ================================================
    # first clean the data by striping unnecessary columns and rows
    switch_cols = ['exp_time_stamp', 'Trial_Number', 'inversion_status', 'inversion_time', 'direction', 'direction_rt']
    base_df = switch_task_data[switch_cols]
    all_direction_keys_df = base_df[(base_df['direction'] == 'left') | (base_df['direction'] == 'right')]
    all_inversions_df = base_df[base_df['inversion_status'] == 'inverted']

    ## Find switches the old-fashioned way
    percept_durations_df = pd.DataFrame()  # went back to df because it is just more organized
    # also b/c each switch comes with a pair of percepts and the first and last key press complicate this even further
    switches_df = pd.DataFrame(columns=['Time', 'Trial_Number', 'To_Percept', 'Time_EyeLink'])
    for trial in switch_trial_timestamps['Trial_Number']:  # for each trial

        timestamps_this_trial = switch_trial_timestamps.query('Trial_Number == @trial')
        current_trial_start_loc = timestamps_this_trial.index[0]  # get the starting location of the current trial

        if trial == switch_trial_timestamps['Trial_Number'].max():  # if this is the last trial

            current_trial_end_loc = switch_trial_timestamps.index[-1]  # make the very last row and apparently this does not throw an error
            current_direction_keys = all_direction_keys_df.loc[current_trial_start_loc:].drop(['exp_time_stamp'], axis=1)

        else:  # if this is any other trial

            current_trial_end_loc = switch_trial_timestamps.query('Trial_Number > @trial').index[0]  # find the last index of this trial
            current_direction_keys = all_direction_keys_df.loc[current_trial_start_loc:current_trial_end_loc].drop(['exp_time_stamp'], axis=1)

        if len(current_direction_keys) >= 2 and len(current_direction_keys['direction'].unique()) > 1:

            if current_direction_keys['direction_rt'].diff().iloc[-1] < 0:
                current_direction_keys = current_direction_keys.head(-1)

            # all_direction_keys_df.loc[current_trial_start_loc:current_trial_end_loc, 'Trial_Number'] = trial  # add a trial number identifier to every row
            current_trial_start_time_eyelink = timestamps_this_trial.iloc[0]['Trial_Start_EyeLink']  # also log the corresponding EyeLink time

            percepts_to_add = pd.DataFrame(current_direction_keys['direction_rt'].diff().tail(-2))  # separate percepts per trial with one layer of brackets
            percepts_to_add['Trial_Number'] = trial  # add a trial identifier
            percept_durations_df = pd.concat([percept_durations_df, percepts_to_add])

            for key in range(len(current_direction_keys)):

                if key >= 1 and current_direction_keys.iloc[key]['direction'] != current_direction_keys.iloc[key - 1]['direction']:
                    switch_time_csv = current_direction_keys.iloc[key]['direction_rt']

                    this_switch = pd.DataFrame({'Time': switch_time_csv,
                                                'To_Percept': current_direction_keys.iloc[key]['direction'],
                                                'Time_EyeLink': current_trial_start_time_eyelink + switch_time_csv * 1000,
                                                'Trial_Number': trial}, index=[0])
                    switches_df = pd.concat([switches_df, this_switch], axis=0)

        # all_inversions_df.loc[current_trial_start_loc:current_trial_end_loc, 'trial_number'] = trial

    switches_df = switches_df.replace('left', -1)
    switches_df = switches_df.replace('right', 1)

    prop_effective_keys = (len(switches_df.query('Trial_Number % 2 != 0'))/
                           len(all_direction_keys_df.query('Trial_Number % 2 != 0'))) # get the proportion of all keys that were actually a switch

    if len(switches_df.columns) <= 2 or switches_df.To_Percept.isna().values.any():
        custom_tools_logger.info('Missing data in the switches; double check the code!')

    ## Outline the end of each percept based on extracted switches =========================================================================================
    # percepts_df = pd.DataFrame()
    # for trial in switches_df.loc[:, 'Trial_Num'].unique():
    #
    #     current_trial = switches_df[switches_df['Trial_Num'] == trial]
    #     percepts_end_df = pd.DataFrame()  # add rows indicating end of percepts in another df to avoid infinite looping
    #
    #     for index in current_trial.iloc:  # first add another row indicating the end of the percept as 0.001 s before the next key
    #
    #         this_percept_end = pd.DataFrame({'Time': index['Time'] - 0.001,
    #                                          'Trial_Num': trial,
    #                                          'To_Percept': -index['To_Percept'],
    #                                          'Time_EyeLink': index['Time_EyeLink'] - 1}, index=[0])
    #         percepts_end_df = pd.concat([percepts_end_df, this_percept_end], axis=0)
    #
    #     if current_trial.iloc[0]['Time'] > 0:  # then add the first percept of every trial as the opposite of the first to_percept
    #
    #         percept_start_row = pd.DataFrame({'Time': 0,
    #                                           'Trial_Num': trial,
    #                                           'To_Percept': -current_trial.iloc[0]['To_Percept'],
    #                                           'Time_EyeLink': trial_timestamps.iloc[int(trial) - 1]['trial_start_eyelink']}, index=[0])
    #
    #         current_trial = pd.concat([percept_start_row, current_trial], axis=0)
    #
    #     current_trial = pd.concat([current_trial, percepts_end_df], axis=0)
    #     current_trial = current_trial.sort_values('Time')
    #     current_trial.reset_index(drop=True, inplace=True)  # reset index here before appending to the larger df so that every switch is in order
    #
    #     for p in np.arange(1, 91, 1):
    #         this_second = pd.DataFrame({'Time': p,
    #                                     'Trial_Num': trial,
    #                                     'To_Percept': 0,
    #                                     'Time_EyeLink': current_trial.iloc[0]['Time_EyeLink'] + p * 1000}, index=[0])
    #         current_trial = pd.concat([current_trial, this_second], axis=0)
    #
    #     current_trial = current_trial.sort_values('Time')
    #     current_trial.reset_index(drop=True, inplace=True)
    #
    #     for index in current_trial.index:
    #         if current_trial.loc[index, 'To_Percept'] == 0:
    #             current_trial.loc[index, 'To_Percept'] = current_trial.iloc[index - 1]['To_Percept']
    #
    #     percepts_df = pd.concat([percepts_df, current_trial], axis=0)
    #
    # percepts_df.reset_index(drop=True, inplace=True)

    ignored_inversions = []
    for trial in switch_trial_timestamps.iloc:
        shapes_this_trial = all_inversions_df[all_inversions_df['Trial_Number'] == trial['Trial_Number']]
        shapes_this_trial_list = shapes_this_trial['inversion_time'].to_list()
        ignored_inversions += [trial['Trial_Start_EyeLink'] + invert * 1000 for invert in shapes_this_trial_list]

    ## Get inversion-related and stimulation-related statistics
    inversion_cols = ['exp_time_stamp', 'Trial_Number', 'inversion', 'inversion_rt']
    base_df = inversion_task_data[inversion_cols]
    all_inversion_keys_df = base_df[(base_df['inversion'] == 'up') | (base_df['inversion'] == 'down')]

    inversions_df = pd.DataFrame(columns=['Time', 'Trial_Number', 'To_Percept', 'Time_EyeLink'])
    for trial in inversion_trial_timestamps['Trial_Number']:  # for each report trial

        timestamps_this_trial = inversion_trial_timestamps.query('Trial_Number == @trial')
        current_trial_start_loc = timestamps_this_trial.index[0]  # get the starting location of the current trial

        if trial == inversion_trial_timestamps['Trial_Number'].max():  # if this is the last trial

            # current_trial_end_loc = inversion_trial_timestamps.index[-1]
            current_trial_end_loc = all_inversions_df.index[-1]
            current_shape_keys = all_inversion_keys_df.loc[current_trial_start_loc:].drop(['exp_time_stamp'], axis=1)
            current_shape_changes = all_inversions_df.loc[current_trial_start_loc:].drop(['exp_time_stamp'], axis=1)

        else:  # if this is any other trial                              

            current_trial_end_loc = inversion_trial_timestamps.query('Trial_Number > @trial').index[0]
            current_shape_keys = all_inversion_keys_df.loc[current_trial_start_loc:current_trial_end_loc].drop(['exp_time_stamp'], axis=1)
            current_shape_changes = all_inversions_df.loc[current_trial_start_loc:current_trial_end_loc].drop(['exp_time_stamp'], axis=1)

        if current_shape_keys['inversion_rt'].diff().iloc[-1] < 0:

            current_shape_keys = current_shape_keys.head(-1)

        all_inversion_keys_df.loc[current_trial_start_loc:current_trial_end_loc, 'trial_number'] = trial
        all_inversions_df.loc[current_trial_start_loc:current_trial_end_loc, 'trial_number'] = trial
        current_trial_start_time_eyelink = timestamps_this_trial['Trial_Start_EyeLink']  # also log the corresponding EyeLink time

        for key in range(len(current_shape_keys)):

            switch_time_csv = current_shape_keys.iloc[key]['inversion_rt']

            this_shape_key = pd.DataFrame({'Time': switch_time_csv,
                                           'To_Percept': current_shape_keys.iloc[key]['inversion'],
                                           'Time_EyeLink': current_trial_start_time_eyelink.iloc[0] + switch_time_csv * 1000,
                                           'Trial_Number': trial}, index=[0])
            inversions_df = pd.concat([inversions_df, this_shape_key], axis=0)

    trial_changed = inversions_df['Trial_Number'] != inversions_df['Trial_Number'].shift(1)
    percept_changed = inversions_df['To_Percept'] != inversions_df['To_Percept'].shift(1)
    mask = trial_changed | percept_changed
    inversions_df_no_dups = inversions_df[mask]
    prop_correct_keys = len(inversions_df_no_dups)/len(inversions_df)

    # Get all the times when the shape changed
    inversion_moments = []
    for trial in trial_timestamps.iloc:

        # if trial == 9:
        #
        #     shapes_this_trial = all_shape_changes_df[all_shape_changes_df['shift_time'] >= trial_timestamps.iloc[trial]['exp_time_stamp']]
        #
        # else:
        #     shapes_this_trial = all_shape_changes_df[(all_shape_changes_df['shift_time'] >= trial_timestamps.iloc[trial]['exp_time_stamp']) &
        #                                          (all_shape_changes_df['shift_time'] <= trial_timestamps.iloc[trial + 1]['exp_time_stamp'])]

        shapes_this_trial = all_inversions_df[all_inversions_df['trial_number'] == trial['Trial_Number']]
        shapes_this_trial_list = shapes_this_trial['inversion_time'].to_list()
        inversion_moments += [trial['Trial_Start_EyeLink'] + invert * 1000 for invert in shapes_this_trial_list]

    # Get simulation-related statistics
    sims_cols = ['switch_status', 'switch_time']
    sims_data = behavioral_data[sims_cols]
    all_sims_df = sims_data[sims_data['switch_status'].notna()]
    # sim_keys_data = behavioral_data[switch_cols + sims_cols]
    all_sim_keys_df = all_direction_keys_df.query('Trial_Number % 2 == 0')

    sims_df = pd.DataFrame()
    for trial in trial_timestamps['Trial_Number']:  # for each report trial

        timestamps_this_trial = trial_timestamps.query('Trial_Number == @trial')
        current_trial_start_loc = timestamps_this_trial.index[0]  # get the starting location of the current trial
        current_trial_start_time_eyelink = timestamps_this_trial['Trial_Start_EyeLink']  # also log the corresponding EyeLink time
        sim_keys_this_trial = all_sim_keys_df.query('Trial_Number == @trial')

        if trial == trial_timestamps['Trial_Number'].max():  # if this is the last trial

            current_trial_end_loc = all_sims_df.index[-1]
            sims_this_trial = all_sims_df.loc[current_trial_start_loc:]

        else:  # if this is any other trial

            current_trial_end_loc = trial_timestamps.query('Trial_Number > @trial').index[0]
            sims_this_trial = all_sims_df.loc[current_trial_start_loc:current_trial_end_loc]

        if len(sims_this_trial):
            sims_this_trial.loc[current_trial_start_loc:current_trial_end_loc, 'Trial_Number'] = trial
            sims_this_trial.loc[:, 'Time_EyeLink'] = current_trial_start_time_eyelink.iloc[0] + sims_this_trial['switch_time'] * 1000

        sim_rt = []
        for sim in range(len(sims_this_trial)):

            if sim == len(sims_this_trial) - 1:  # if this is the last trial
                sim_intervals_this_trial = sim_keys_this_trial[sim_keys_this_trial['direction_rt'] < sims_this_trial.iloc[sim]['switch_time']]
            else:
                sim_intervals_this_trial = sim_keys_this_trial[(sim_keys_this_trial['direction_rt'] > sims_this_trial.iloc[sim]['switch_time']) &
                                                               (sim_keys_this_trial['direction_rt'] < sims_this_trial.iloc[sim+1]['switch_time'])]
                
            if len(sim_intervals_this_trial):  # if there are any keypresses following this simulated switch but before the next one
                # sims_this_trial.loc[:, 'Simulated_Swtich_RT'] = sim_intervals_this_trial['direction_rt'] - sims_this_trial.iloc[sim]['switch_time']
                sim_rt += [sim_intervals_this_trial.iloc[0]['direction_rt'] - sims_this_trial.iloc[sim]['switch_time']]

            else:
                # sims_this_trial.loc[:, 'Simulated_Swtich_RT'] = -1
                sim_rt += [-1]

        sims_this_trial = sims_this_trial.assign(Simulated_Switch_RT=sim_rt)
        sims_df = pd.concat([sims_df, sims_this_trial], axis=0)

    sims_df = sims_df.drop(['switch_status'], axis=1)

    return switches_df, ignored_inversions, prop_effective_keys, inversions_df_no_dups, inversion_moments, prop_correct_keys, sims_df


def get_okn_switches(path, obs, condition, output_path, gaze_data, trial_sequence, win_len_okn_ms=1500, plot=True):
    """
    Reads in cleaned gaze data in the forms of dataframes to identify perceptual switches. Note that although cleaned gaze data has two time series
    (an uncollated and a collated), here because blinks were extracted based on the uncollated raw time, fitting linear curves, removing blink buffers and
    averaging samples in blink buffers are all done on the uncollated raw time series.
    Args:
        path (string): absolute path within each observer's folder where data files are stored
        obs (string): string identifier for observer
        condition (string): experimental condition identifier for the files
        output_path (string): absolute path within each observer's folder where output will be stored
        gaze_data (Pandas DataFrame): cleaned and collated gaze positions and time points returned by custom_gaze_cleaning.
        trial_sequence (Pandas DataFrame): cleaned data structure that has logged, in order, the start and time from both PsychoPy and EyeLink of each trial

    Returns:
        switches_df (Pandas DataFrame): all perceptual switches above the threshold (cosine larger than .85)
        percepts_df (Pandas DataFrame): all OKN-derived percepts that met the minimum dominance duration requirement
        percept_durations_df (Pandas DataFrame): duration of all retained OKN-based percepts

    """
    custom_tools_logger.info('Getting perceptual switches from eye movements...')

    cleaned_filename = '%s_%s_%s' % (obs, condition, 'cleaned.xlsx')
    output_dir = os.path.join(output_path, 'displacement_switches')
    if 'displacement_switches' not in os.listdir(output_path):
        os.mkdir(output_dir)

    if cleaned_filename in os.listdir(output_path):

        with pd.ExcelFile(os.path.join(output_path, cleaned_filename)) as xls:
            if 'OKN_Switches' in xls.sheet_names:
                print(f"The sheet for OKN switches already exists for " + obs)
                switches_df = pd.read_excel(os.path.join(output_path, cleaned_filename), sheet_name='OKN_Switches')

            # if 'okn_percepts' in xls.sheet_names:
            #     print(f"The sheet for OKN percepts already exists for " + obs)
            #     percepts_df = pd.read_excel(os.path.join(output_path, cleaned_filename), sheet_name='okn_percepts')
            #
            # if 'okn_percept_durations' in xls.sheet_names:
            #     print(f"The sheet for OKN percept duration already exists for " + obs)
            #     percept_durations_df = pd.read_excel(os.path.join(output_path, cleaned_filename), sheet_name='okn_percept_durations')

    else:
        ## First organize blinks by trial
        events_path = os.path.join(path, 'events')
        blinks_filename = [file for file in os.listdir(events_path) if 'blinks' in file and obs in file][0]
        blinks_ar = np.load(os.path.join(events_path, blinks_filename), allow_pickle=True)
        blinks_df = pd.DataFrame(blinks_ar, columns=['T_Start', 'T_End'])
        blink_by_trial_df = pd.DataFrame()

        for seq in trial_sequence.index:

            trial_number = trial_sequence.loc[seq, 'Trial_Number']
            blinks_this_trial = blinks_df[(blinks_df['T_End'] >= trial_sequence.loc[seq, 'Trial_Start_EyeLink'])
                                          & (blinks_df['T_Start'] <= trial_sequence.loc[seq, 'Trial_End_EyeLink'])]
            blinks_this_trial = blinks_this_trial.assign(Trial_Number=trial_number)
            blink_by_trial_df = pd.concat([blink_by_trial_df, blinks_this_trial], axis=0)  # this gets rid of blinks not in a trial

        gaze_samples_for_okn = copy.deepcopy(gaze_data)  # initiate a df for gaze samples free of smooth pursuit

        ## Create time windows of 1500 ms over cleaned gaze data and fit linear to estimate direction =======================================================
        custom_tools_logger.info('Fitting linear curves to time windows...')
        win_step_okn_ms = 20  # interval at which the gaze-sampling time windows are created
        switches_df = pd.DataFrame()
        
        for trial in trial_sequence['Trial_Number']:

            this_trial = gaze_samples_for_okn[gaze_samples_for_okn['Trial_Number'] == trial]
            if len(this_trial):
                win_range_ar = np.arange(this_trial.iloc[0]['Time'], this_trial.iloc[-1]['Time'] - win_len_okn_ms, win_step_okn_ms)
            else:
                continue

            for win in win_range_ar:  # in all the windows in this current trial

                gaze_this_win = this_trial[(this_trial['Time'] >= win) & (this_trial['Time'] < win + win_len_okn_ms)]

                # if len(gaze_this_win) < 2:
                #     continue

                if len(gaze_this_win) < 10:  # Not enough for reliable curve fitting
                    cos_this_win = 0

                else:
                    curve_for_adjacent = optimize.curve_fit(linear_function, gaze_this_win['Time'], gaze_this_win['Collated_X'])  # x/t
                    curve_for_opposite = optimize.curve_fit(linear_function, gaze_this_win['Time'], gaze_this_win['Avg_Y'])  # y/t
                    cos_this_win = np.cos(np.arctan2(curve_for_opposite[0][0], curve_for_adjacent[0][0]))

                this_snippet = pd.DataFrame({'T_Start': win,
                                            'Switch_Moment': win + win_len_okn_ms / 2,
                                            'Trial_Number': trial,
                                            'Cosine': cos_this_win}, index=[0])
                switches_df = pd.concat([switches_df, this_snippet], axis=0)

        switches_df.reset_index(drop=True, inplace=True)

        ## Find buffered blinks from percepts and replace them with average of the previous three windows ======================================================
        pre_blink_buffer = 250
        post_blink_buffer = 400
        num_samples_to_avg = round(100 / win_step_okn_ms)

        for blink in blink_by_trial_df.iloc:

            samples_to_interpolate = switches_df[(switches_df.loc[:, 'Switch_Moment'] >= blink[0] - pre_blink_buffer) &
                                                 (switches_df.loc[:, 'Switch_Moment'] <= blink[1] + post_blink_buffer)]

            if len(samples_to_interpolate):
                indices_to_replace = samples_to_interpolate.index

                switches_df.loc[indices_to_replace, 'Cosine'] = \
                    (switches_df.loc[(indices_to_replace[0] - num_samples_to_avg):(indices_to_replace[0] - 1)]['Cosine'] +
                     switches_df.loc[(indices_to_replace[-1] + 1):(indices_to_replace[-1] + num_samples_to_avg)]['Cosine'])/(num_samples_to_avg*2)

        ## Determine the cosine thresholds based on individual displacement
        positive_cos_threshold = np.percentile(switches_df.query('Trial_Number != 0 and Cosine > 0')['Cosine'], 70)
        negative_cos_threshold = np.percentile(switches_df.query('Trial_Number != 0 and Cosine < 0')['Cosine'], 30)
        # excluding the gaze signal from simulated trials should retain more individual differences in the data
        print(f"Cosine threshold: {positive_cos_threshold} and {negative_cos_threshold}")
        # positive_cos_threshold = .7
        # negative_cos_threshold = -.7

        ## Determine preliminary perceived directions
        directions = []
        for c in switches_df.iloc:

            if c['Cosine'] >= positive_cos_threshold:
                directions += [1]

            elif c['Cosine'] <= negative_cos_threshold:
                directions += [-1]

            else:
                directions += [0]

        switches_df = switches_df.assign(Cosign=directions)  # cosign, get it ?
        custom_tools_logger.info('Assigning switches based on dominance duration...')

        ## Mark percepts based on sign and dominance duration ==================================================================================================
        # Commented on 2025-08-13: what if the length of the sliding time window is dependent on the average duration of this individual's pursuit segements
        min_t_dom_ms = 500  # set a minimum dominance duration for the preceding switch to be marked and kept
        # min_samples_dom = round(min_t_dom_ms / win_step_okn_ms)  # dominance duration threshold in number of samples

        # mark all moments between differently marked perceived directions as potential switch candidates; this is not to exclude 0-Cosign moments,
        # but to include switches that are immediate and sandwiched between two already-marked percepts
        possible_percepts = switches_df[switches_df['Cosign'] != 0]  # find all the already-marked percepts
        switches_df.loc[:, 'Switch'] = 0  # make a dummy-coded column to indicate whether there is a switch at each given time point
        switches_df.loc[:, 'Following_Percept'] = 0

        for m in range(len(possible_percepts) - 1):

            if possible_percepts.iloc[m]['Cosign'] != possible_percepts.iloc[m + 1]['Cosign']:  # if the next percept is marked a different sign

                loc_this_percept_end = int(possible_percepts.iloc[m].name)
                loc_next_percept_start = int(possible_percepts.iloc[m + 1].name)
                # switches_df.loc[loc_next_percept_start, 'Switch'] = 1
                
                midpoint = loc_this_percept_end + round((loc_next_percept_start - loc_this_percept_end) / 2)

                if midpoint in switches_df.index:  # if this midpoint still exists in the fitted observations

                    switches_df.loc[midpoint, 'Switch'] = 1  # mark the midpoint as the time at which a switch happened
                    switches_df.loc[midpoint, 'Following_Percept'] = possible_percepts.iloc[m + 1]['Cosign']

                else:  # if it does not exist in the fitted observations due to being part of a blink or just not
                    # being the halfway point of an observation window
                    closest_midpoint = min(switches_df.index, key=lambda x: abs(x - midpoint))
                    switches_df.loc[closest_midpoint, 'Switch'] = 1
                    switches_df.loc[closest_midpoint, 'Following_Percept'] = possible_percepts.iloc[m + 1]['Cosign']

        # for each switch pair that is less than 500 ms apart, remove/unmark both switches because they would sandwich a shorter-than-500-ms percept
        switches_only = switches_df[switches_df['Switch'] == 1]
        for trial in trial_sequence:

            switches_this_trial = switches_only[switches_only['Trial_Number'] == trial]
            t_dom_this_trial = switches_this_trial[['Switch_Moment', 'Switch']].diff().tail(-1)  # do this for at least two columns so that the result is still a df

            for t in range(len(t_dom_this_trial)):

                if t_dom_this_trial.iloc[t]['Switch_Moment'] <= min_t_dom_ms:  # if the duration between those switches are shorter than the threshold

                    switch_1_to_replace = t_dom_this_trial.iloc[t - 1].name
                    switch_2_to_replace = t_dom_this_trial.iloc[t].name
                    switches_df.loc[switch_1_to_replace:switch_2_to_replace, 'Switch'] = 0

        # switches_df.loc[:, 'Following_Percept'] = switches_df.loc[:, 'Cosign']
        # switches_df.loc[switches_df['Cosine'] < 0, 'Following_Percept'] = -1
        # switches_df.loc[switches_df['Cosine'] > 0, 'Following_Percept'] = 1
        ## Mark percepts based on the average sign of the cosine values ========================================================================================
        percepts_df = pd.DataFrame()  # make another df for percepts here b/c each percept needs to be added separately
        percept_durations_df = pd.DataFrame()
        switches_filtered = switches_df[switches_df.loc[:, 'Switch'] == 1]  # get the updated switches with short-dominance percepts removed

        for trial in trial_sequence['Trial_Number']:

            percepts_this_trial = switches_df[switches_df['Trial_Number'] == trial]
            switches_this_trial = switches_filtered[switches_filtered['Trial_Number'] == trial]

            # originally the first period of time in each trial is artificially added to the duration of the first percept; currently that is not the case
            # because the first percept takes some time to settle and it wouldn't really make sense to add the first bit of extra time
            #
            # if len(switches_this_trial):
            #     # mark the first percept separately
            #     first_percept = percepts_this_trial.loc[0: switches_this_trial.iloc[0].name - 1]  # the first switch signifies the end of the first percept
            #
            #     if len(first_percept):
            #
            #         if first_percept['Cosine'].mean() > 0:  # mark the entire period before the first switch as one percept
            #             first_percept.loc[:, 'Percept'] = 1
            #
            #         else:
            #             first_percept.loc[:, 'Percept'] = -1
            #
            #         percepts_df = pd.concat([percepts_df, first_percept])

            if len(switches_this_trial):

                for switch in range(len(switches_this_trial) - 1):  # subsequent percepts following each switch

                    next_percept = percepts_this_trial.loc[switches_this_trial.iloc[switch].name:switches_this_trial.iloc[switch + 1].name - 1]

                    if not len(next_percept):
                        continue

                    next_percept.loc[:, 'Percept'] = percepts_this_trial.iloc[switch]['Cosign']

                    percepts_df = pd.concat([percepts_df, next_percept], axis=0)

                percepts_to_add = pd.DataFrame(switches_this_trial['Switch_Moment'].diff().tail(-1))

                if len(percepts_to_add):
                    percepts_to_add.loc[:, 'Trial_Number'] = trial
                    percept_durations_df = pd.concat([percept_durations_df, percepts_to_add], axis=0)

        switches_df = switches_df.query('Switch == 1')

        if plot == True:
            custom_tools_logger.info('Saving plots for comparison...')
            for trial in trial_sequence['Trial_Number'].unique():

                gaze_this_trial = gaze_data.query('Trial_Number == @trial')
                switches_this_trial = switches_df.query('Trial_Number == @trial')

                fig, this_plot = plt.subplots(figsize=(18, 6))
                this_plot.plot(gaze_this_trial['Time'], gaze_this_trial['Collated_X'], c='forestgreen', lw=2)
                for s in switches_this_trial.iloc:
                    this_plot.axvline(s['Switch_Moment'], lw=2, c='k', ls='--')
                this_plot.set_title('Collated Gaze & Perceptual Switches', fontsize=16)
                this_plot.set_xlabel('Time', fontsize=16)
                this_plot.set_ylabel('Gaze Position', fontsize=16)
                customize_subplots(this_plot, lw=3, size=16)
    
                fig_name = '%s_%s_%s' % (obs, trial, 'displacement.pdf')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, fig_name), dpi=50, bbox_inches='tight')
                plt.close()

    return switches_df #, percepts_df, percept_durations_df


def find_nearby_okn_events(trial_timestamps, behavioral_switches, okn_switches, pre_switch_buffer=3000, post_switch_buffer=2000):
    """

    Args:
        trial_timestamps: a df with block and trial order and number; both PsychoPy and Eyelink times are also included as separate columns
        behavioral_switches:  a df with already coded behavioral switches, including moments and percepts
        okn_switches: either a df with already coded OKN switches, including moments and percepts, or a list that has two embedded lists within corresponding to
        switch moments and switch percepts

    Returns:
        same_switches_nearby: a list of OKN switches near behavioral switches that indicate same directions
        oppo_switches_nearby: a list of OKN switches near behavioral switches that indicate opposite directions

    """
    same_switches_nearby = []
    oppo_switches_nearby = []
    for trial in trial_timestamps['Trial_Number']:

        behavior_this_trial = behavioral_switches[behavioral_switches['Trial_Number'] == trial]
        intervals_this_trial = [[s - pre_switch_buffer, s + post_switch_buffer] for s in behavior_this_trial['Time_EyeLink']]
        start_time_this_trial = trial_timestamps.query('Trial_Number == @trial')['Trial_Start_EyeLink'].iloc[0]
        end_time_this_trial = trial_timestamps.query('Trial_Number == @trial')['Trial_End_EyeLink'].iloc[0]

        if type(okn_switches) == pd.DataFrame:  # the displacement method would input a dataframe here
            okn_this_trial = okn_switches[okn_switches['Trial_Number'] == trial]

            for key in range(len(intervals_this_trial)):
                okn_this_interval = okn_this_trial[(okn_this_trial['Switch_Moment'] >= intervals_this_trial[key][0]) &
                                                   (okn_this_trial['Switch_Moment'] <= intervals_this_trial[key][1])]

                if len(okn_this_interval):

                    for eye in range(len(okn_this_interval)):

                        if okn_this_interval.iloc[eye]['Following_Percept'] == \
                                behavior_this_trial.iloc[key]['To_Percept']:

                            same_switches_nearby += [okn_this_interval.iloc[eye]['Switch_Moment'] -
                                                     behavior_this_trial.iloc[key]['Time_EyeLink']]

                        else:
                            oppo_switches_nearby += [okn_this_interval.iloc[eye]['Switch_Moment'] -
                                                     behavior_this_trial.iloc[key]['Time_EyeLink']]

        elif type(okn_switches) == dict:  # whereas the velocity method would input a dictionary that has two lists: switch moments and percepts
            okn_this_trial = okn_switches['switch_times']
            percepts_this_trial = okn_switches['switch_percepts']

            for key in range(len(intervals_this_trial)):

                # if this switch is too close to the beginning or the end of a trial
                if intervals_this_trial[key][0] < start_time_this_trial:  # if this switch is too close to the beginning of the trial
                    okn_this_interval = [s for s in okn_this_trial if s <= intervals_this_trial[key][0] and s >= start_time_this_trial]

                elif intervals_this_trial[key][1] > end_time_this_trial:  # if this switch is too close to the end of the trial
                    okn_this_interval = [s for s in okn_this_trial if s >= intervals_this_trial[key][1] and s <= end_time_this_trial]
                else:
                    okn_this_interval = [s for s in okn_this_trial if s >= intervals_this_trial[key][0] and s <= intervals_this_trial[key][1]]

                if len(okn_this_interval):

                    for eye in range(len(okn_this_interval)):  # this is wrong, here the index needs to match between okn AND percepts this trial

                        if percepts_this_trial[eye] == behavior_this_trial.iloc[key]['To_Percept']:

                            same_switches_nearby += [okn_this_interval[eye] - behavior_this_trial.iloc[key]['Time_EyeLink']]

                        else:
                            oppo_switches_nearby += [okn_this_interval[eye] - behavior_this_trial.iloc[key]['Time_EyeLink']]

        # for interval_index, interval in enumerate(intervals_this_trial):
        #     okn_this_interval = okn_this_trial[
        #         (okn_this_trial['T_Mid'] >= interval[0]) & (okn_this_trial['T_Mid'] <= interval[1])
        #     ]
        #
        #     if not okn_this_interval.empty:
        #         for okn_event_index, okn_event in okn_this_interval.iterrows():
        #             behavior_event = behavior_this_trial.iloc[interval_index]
        #
        #             if okn_event['Following_Percept'] == behavior_event['To_Percept']:
        #                 same_switches_nearby.append(okn_event['T_Mid'] - behavior_event['Time_EyeLink'])
        #             else:
        #                 oppo_switches_nearby.append(okn_event['T_Mid'] - behavior_event['Time_EyeLink'])



    return same_switches_nearby, oppo_switches_nearby


def get_significant_clusters(data, conditions, alpha):
    """

    Args:
        data (Pandas DataFrame): df with a column containing t-scores and a column containing p-values
        alpha: significance level
    """
    if len(conditions) > 1:

        cluster_time_points = []
        for condition in conditions:

            cols_to_keep = [c for c in data.columns if condition in c or 'time' in c]
            some_data = data[cols_to_keep]

            clusters_this_condition = []
            for i in range(len(some_data)):  # for each condition, find the start and end of clusters, then include all the in-between data points
                this_point = some_data.iloc[i]

                if i == 0 and this_point['p_'+condition] < alpha:  # if the first data point is significant
                    if some_data.iloc[i + 1]['p_'+condition] < alpha and np.sign(this_point['t_'+condition]) == np.sign(
                            some_data.iloc[i + 1]['t_'+condition]):  # and if the next data point is also significant and has the same sign
                        clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'start']]

                    elif some_data.iloc[i + 1]['p_'+condition] > alpha or np.sign(this_point['t_'+condition]) != np.sign(
                            some_data.iloc[i + 1]['t_'+condition]):  # else if the next data point is not significant or has a different sign
                        clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'only']]

                elif i < len(some_data) - 1 and some_data.iloc[i]['p_'+condition] < alpha:  # if this data point is significant

                    if some_data.iloc[i - 1]['p_' + condition] > alpha or np.sign(this_point['t_' + condition]) != np.sign(
                            some_data.iloc[i - 1]['t_' + condition]):  # if the previous data point was not significant or had a different sign

                        if some_data.iloc[i + 1]['p_'+condition] < alpha and np.sign(this_point['t_'+condition]) == np.sign(
                                some_data.iloc[i + 1]['t_'+condition]):  # if the next data point is significant and has the same sign
                            clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'start']]

                        if some_data.iloc[i + 1]['p_'+condition] > alpha or np.sign(this_point['t_'+condition]) != np.sign(
                                some_data.iloc[i + 1]['t_'+condition]):  # if the next point is not significant or has a different sign
                            clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'only']]

                    elif some_data.iloc[i - 1]['p_'+condition] < alpha and np.sign(this_point['t_'+condition]) == np.sign(
                            some_data.iloc[i - 1]['t_'+condition]):  # if the previous data point was significant and had the same sign

                        if some_data.iloc[i + 1]['p_'+condition] > alpha or np.sign(this_point['t_'+condition]) != np.sign(
                                some_data.iloc[i + 1]['t_'+condition]):  # if the next point is not significant
                            clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'end']]

                elif i == len(some_data) - 1 and this_point['p_'+condition] < alpha:  # if the last data point is significant
                    if some_data.iloc[i - 1]['p_'+condition] < alpha and np.sign(this_point['t_'+condition]) == np.sign(
                            some_data.iloc[i - 1]['t_'+condition]):  # if the previous data point is also significant
                        clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'end']]

            cluster_time_points += [clusters_this_condition]

    else:
        condition = conditions[0]
        some_data = data
        clusters_this_condition = []
        for i in range(len(some_data)):  # for each condition, find the start and end of clusters, then include all the in-between data points
            this_point = some_data.iloc[i]

            if i == 0 and this_point['p_values'] < alpha:  # if the first data point is significant
                if some_data.iloc[i + 1]['p_values'] < alpha and np.sign(this_point['t_scores']) == np.sign(
                        some_data.iloc[i + 1]['t_scores']):  # and if the next data point is also significant and has the same sign
                    clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'start']]

                elif some_data.iloc[i + 1]['p_values'] > alpha or np.sign(this_point['t_scores']) != np.sign(
                        some_data.iloc[i + 1]['t_scores']):  # else if the next data point is not significant or has a different sign
                    clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'only']]

            elif i < len(some_data) - 1 and some_data.iloc[i]['p_values'] < alpha:  # if this data point is significant

                if some_data.iloc[i - 1]['p_values'] > alpha or np.sign(this_point['t_scores']) != np.sign(
                        some_data.iloc[i - 1]['t_scores']):  # if the previous data point was not significant or had a different sign

                    if some_data.iloc[i + 1]['p_values'] < alpha and np.sign(this_point['t_scores']) == np.sign(
                            some_data.iloc[i + 1]['t_scores']):  # if the next data point is significant and has the same sign
                        clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'start']]

                    if some_data.iloc[i + 1]['p_values'] > alpha or np.sign(this_point['t_scores']) != np.sign(
                            some_data.iloc[i + 1]['t_scores']):  # if the next point is not significant or has a different sign
                        clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'only']]

                elif some_data.iloc[i - 1]['p_values'] < alpha and np.sign(this_point['t_scores']) == np.sign(
                        some_data.iloc[i - 1]['t_scores']):  # if the previous data point was significant and had the same sign

                    if some_data.iloc[i + 1]['p_values'] > alpha or np.sign(this_point['t_scores']) != np.sign(
                            some_data.iloc[i + 1]['t_scores']):  # if the next point is not significant
                        clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'end']]

            elif i == len(some_data) - 1 and this_point['p_values'] < alpha:  # if the last data point is significant
                if some_data.iloc[i - 1]['p_values'] < alpha and np.sign(this_point['t_scores']) == np.sign(
                        some_data.iloc[i - 1]['t_scores']):  # if the previous data point is also significant
                    clusters_this_condition += [[condition, this_point.name, this_point['deconvolved_time_points'], 'end']]

        cluster_time_points = clusters_this_condition

    return cluster_time_points


def invert_random_curves(data, scores, condition, alpha):
    """

    Args:
        data (Pandas DataFrame):
        test_statstics (Pandas DataFrame):
        condition_names (list):
        alpha (numeric): p-value threshold

    """

    # First get columns from the test statistics df that correspond to this condition
    cols_to_keep = [c for c in scores.columns if condition in c or 'time' in c]
    og_scores = scores[cols_to_keep]

    inversion_signs = [-1, 1]
    most_extreme_clusters = []

    for n in range(2000):

        if len(most_extreme_clusters) == 1000:
            break
            
        shuffled_data = copy.deepcopy(data)
        shuffled_data = shuffled_data.apply(lambda x: x * inversion_signs[np.random.randint(2) % 2], axis=0)  # randomly change the sign for some curves

        t_scores = []  # make empty lists to be turned into columns later
        p_values = []
        shuffled_scores = pd.DataFrame(og_scores['deconvolved_time_points'])

        for t in range(len(shuffled_data)):

            t_score_this_time, p_value_this_time = st.ttest_1samp(shuffled_data.iloc[t], 0)[0:2]  # run a one-sample t-test between each row and 0
            t_scores += [t_score_this_time]
            p_values += [p_value_this_time]

        shuffled_scores = shuffled_scores.assign(t_scores=t_scores, p_values=p_values)
        significant_data_points = shuffled_scores[shuffled_scores['p_values'] < alpha]  # only keep the significant data points

        if significant_data_points.empty:
            most_extreme_clusters += [0]
            continue  # skip the rest of the loop if there is no significant data point in this iteration
            
        else:
            clusters_this_iteration = []
            cluster_time_points = get_significant_clusters(shuffled_scores, [condition], .01)

            for cluster in cluster_time_points:

                if cluster[3] == 'only':
                    mass_this_cluster = scores.iloc[cluster[1]]['t_' + cluster[0]]
                    # this_cluster = pd.DataFrame({'condition': cluster[0], 't_score': mass_this_cluster,
                    #                              'start_time': cluster[2],
                    #                              'end_time': cluster[2]}, index=[0])

                if cluster[3] == 'start':  # if this time point marks the start of a cluster
                    t_score_this_cluster = cluster[0]
                    start_index_this_cluster = cluster[1]  # log the index and skip the rest of the loop so this variable won't be affected until the next cluster
                    start_time_this_cluster = cluster[2]
                    continue  # this is only here so that clusters that last a few time points won't add duplicate rows to the final df

                if cluster[3] == 'end':
                    end_index_this_cluster = cluster[1]  # log the ending index
                    end_time_this_cluster = cluster[2]
                    mass_this_cluster = scores.iloc[start_index_this_cluster:end_index_this_cluster + 1]['t_' + cluster[0]].sum()
                    # this_cluster = pd.DataFrame({'condition': cluster[0], 't_score': mass_this_cluster,
                    #                              'start_time': start_time_this_cluster,
                    #                              'end_time': end_time_this_cluster}, index=[0])

                clusters_this_iteration += [mass_this_cluster]

            if len(clusters_this_iteration):

                if len(clusters_this_iteration) > 1:  # if there are multiple clusters
                    extreme_values = [max(clusters_this_iteration), min(clusters_this_iteration)]
                    if extreme_values[1] < 0:
                        if extreme_values[0] > abs(extreme_values[1]):  # if the positive score is larger than the absolute value of the negative one
                            most_extreme_clusters += [extreme_values[0]]
                        else:
                            most_extreme_clusters += [extreme_values[1]]
                    # largest_clusters_per_iteration += [clusters_this_iteration]  # this would be a single numeric instead of a list

                else:  # if there is only one cluster
                    most_extreme_clusters += [clusters_this_iteration[0]]  # this would still be a list if there is only one cluster

            else:
                largest_single_data_point = significant_data_points['t_scores'].max()
                smallest_single_data_point = significant_data_points['t_scores'].min()
                if smallest_single_data_point < 0:
                    if largest_single_data_point > abs(smallest_single_data_point):
                        most_extreme_clusters += [largest_single_data_point]
                    else:
                        most_extreme_clusters += [smallest_single_data_point]

    return most_extreme_clusters



def compute_velocity_from_smoothed_positions(gaze_data, sampling_rate=500):
    """
    Compute instantaneous horizontal velocity using gradient estimation.

    Args:
        gaze_data: Pandas DataFrame with 'Avg_X' column for preprocessed horizontal positions
                   and 'Collated_X' column for collated horizontal positions.
        sampling_rate: Sampling rate in Hz (default: 500 Hz)

    Returns:
        velocity: Array of instantaneous velocities in pixels/second
    """
    # Check minimum data length
    n_points = len(gaze_data)
    if n_points < 3:
        print(f"Warning: Too few data points ({n_points}), returning zeros")
        return np.zeros(n_points)

    # Handle NaN values
    positions = gaze_data['Collated_X'].values
    valid_mask = ~np.isnan(positions)
    n_valid = np.sum(valid_mask)

    if n_valid < 3:
        print(f"Warning: Too few valid data points ({n_valid}), returning NaNs")
        return np.full(n_points, np.nan)

    # Determine window length
    desired_window = 25  # 50ms at 500Hz

    # Window must be odd, less than data length, and at least 3
    window_length = min(desired_window, n_valid)
    if window_length % 2 == 0:
        window_length -= 1
    window_length = max(3, window_length)

    # Polyorder must be less than window_length
    # For Savitzky-Golay: polyorder < window_length
    polyorder = min(3, window_length - 1)

    # Additional safety check
    if polyorder >= window_length:
        polyorder = window_length - 1
    if polyorder < 1:
        polyorder = 1

    print(f"Debug: n_points={n_points}, n_valid={n_valid}, window={window_length}, poly={polyorder}")

    try:
        # Option 1: Process only valid data
        if n_valid < n_points:
            # Extract valid data
            valid_positions = positions[valid_mask]

            # Smooth valid positions
            smoothed_valid = savgol_filter(valid_positions, window_length, polyorder, mode='nearest')

            # Compute velocity on smoothed data
            velocity_valid = savgol_filter(smoothed_valid, window_length, polyorder,
                                           deriv=1, mode='nearest') * sampling_rate

            # Put back in full array
            velocity = np.full(n_points, np.nan)
            velocity[valid_mask] = velocity_valid

        else:
            # Option 2: All data is valid
            smoothed_x = savgol_filter(positions, window_length, polyorder, mode='nearest')
            velocity = savgol_filter(smoothed_x, window_length, polyorder,
                                     deriv=1, mode='nearest') * sampling_rate

    except ValueError as e:
        print(f"Savgol filter failed: {e}")
        print(f"Falling back to numpy gradient method")

        # Fallback: Use numpy gradient
        if n_valid < n_points:
            valid_positions = positions[valid_mask]
            velocity_valid = np.gradient(valid_positions) * sampling_rate
            velocity = np.full(n_points, np.nan)
            velocity[valid_mask] = velocity_valid
        else:
            velocity = np.gradient(positions) * sampling_rate

    return velocity


def compute_velocity_thresholds(gaze_data, percentile=75, data_range='separate'):
    """
    Compute velocity thresholds using the specified method, and filter gaze data using the thresholds.

    Parameters:
    - gaze_data: DataFrame with 'Velocity' column
    - percentile: percentile to use for final threshold calculation
    - data_range: 'mixed' for single threshold, 'separate' for positive/negative thresholds

    Returns:
    - If data_range='mixed': single threshold value
    - If data_range='separate': [positive_threshold, negative_threshold]
    """

    if data_range == 'mixed':

        lower_bound = np.percentile(np.abs(gaze_data['Velocity']), 100-percentile)
        upper_bound = np.percentile(np.abs(gaze_data['Velocity']), percentile)

        # Filter based on absolute values
        filtered_gaze_data = gaze_data.query('abs(Velocity) >= @lower_bound and abs(Velocity) <= @upper_bound')
        velocity_threshold = np.percentile(np.abs(filtered_gaze_data['Velocity']), percentile)

        return velocity_threshold

    else:  # data_range == 'separate'
        # Separate handling for positive and negative velocities
        positive_velocities = gaze_data[gaze_data['Velocity'] > 0]['Velocity']
        negative_velocities = gaze_data[gaze_data['Velocity'] < 0]['Velocity']

        positive_threshold = np.percentile(positive_velocities, percentile)
        negative_threshold = np.percentile(negative_velocities, 100-percentile)

        # Return as absolute values for consistency with the detection function
        return [positive_threshold, negative_threshold]


def plot_velocity_distribution(all_velocities, adaptive_threshold, output_path, obs):
    """
    Plot velocity distribution with adaptive threshold for diagnostic purposes.
    """
    plt.figure(figsize=(10, 6))

    # Histogram
    plt.hist(all_velocities, bins=100, alpha=0.7, density=True, edgecolor='black')

    # Add vertical lines for thresholds
    plt.axvline(adaptive_threshold, color='r', linestyle='--', linewidth=2,
                label=f'Adaptive threshold: ±{adaptive_threshold:.1f}')
    plt.axvline(-adaptive_threshold, color='r', linestyle='--', linewidth=2)

    # Add KDE
    if len(all_velocities) > 100:
        kde = gaussian_kde(all_velocities)
        x_range = np.linspace(all_velocities.min(), all_velocities.max(), 1000)
        plt.plot(x_range, kde(x_range), 'k-', linewidth=2, label='KDE')

    plt.xlabel('Velocity (pixels/second)')
    plt.ylabel('Density')
    plt.title(f'Velocity Distribution for Observer {obs}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Save figure
    plt.savefig(os.path.join(output_path, f'{obs}_velocity_distribution.png'), dpi=150)
    plt.close()


def custom_gaze_cleaning_and_offset(path, obs, condition, output_path, samples_filename, high_pass_intervals_ms, trial_sequence, subfolder):
    """
	Reads in the raw sample Eyelink file, cleaned saccades and blinks to produce a cleaned dataframe for collated gaze positions. This function first averages
	horizontal gaze position between the eyes, and collates time so that there is no displacement in time. Then based on the cleaned saccades from
	eye_processing_tools.get_saccades() and interpolated blinks from eye_processing_tools.get_blinks_and_missing_data(), samples within 20 milliseconds
	of a saccade or 50 milliseconds of a blink are removed. Lastly, any displacement as a result of removing buffered saccades and blinks is collated such that
	the corresponding points in Eyelink time and horizontal positions were connected.

	Arguments:
	    path (string): absolute path to the folder where the event file and other related files are
	    obs (string): observer/participant number; note that this is almost never a float
	    condition (string): in the disparity experiments in 2025, condition is either 0 (report switches first) or 1 (report inversions first)
	    output_path (string): absolute path to the folder where any data output is stored
	    obs (string): string identifier for observer
	    samples_filename (string): string specifying the name of the samples asc file
	    high_pass_intervals_ms (list): periods to apply band pass filter to
	    trial_sequence (Pandas DataFrame): a df with block and trial order and number; both PsychoPy and Eyelink times are also included as separate columns
	    session (string): string specifying the order in which a given observer participated in the experiment conditions
	    subfolder (string): name of the subfolder where plots are saved for sanity checks

	Returns:
	    collated_gaze_df (Pandas DataFrame): cleaned gaze data. Gaze positions from sample files were first filtered to only include data points within the high
	pass intervals (i.e. actual trials). Both horizontal and vertical gaze positions were averaged between the eyes. Then, any sample that was 20 ms or less
	away from a saccade, or 50 ms or less away from a blink was excluded.
            Time (numeric): EyeLink time in ms during the band pass periods
            Avg_X (numeric): raw horizontal gaze positions averaged between the eyes
            Avg_Y (numeric): raw vertical gaze positions averaged between the eyes
            Collated_Time (numeric): continuous time in ms after removing displacements
            Trial_Number (numeric): trial mark for each block (1-10)
            Collated_X (numeric): horizontal gaze positions after removing displacements

    blink_by_trial_df (Pandas DataFrame): blink data filtered and separated by trial so that blinks outside the trials are excluded. Note that the trial labels
    in this df are accurate, but they are derived from uncollated times, meaning that later on when we are dealing with averaging gaze displacement in blink
    buffer windows, we need to be careful and match the times.
        T_Start (numeric): EyeLink time in ms at which each blink starts
        T_End (numeric): EyeLink time in ms at which each blink ends
        Trial_Label (string): trial locator for blinks, in the form of 'condition_trial', same as all other trial labels

	"""

    custom_tools_logger.info('Cleaning gaze for observer ' + obs + '...')

    output_dir = os.path.join(output_path, subfolder)
    if subfolder not in os.listdir(output_path):
        os.mkdir(output_dir)

    cleaned_filename = obs + '_cleaned_gaze.csv'
    if cleaned_filename in os.listdir(output_path):

        cleaned_gaze = pd.read_csv(os.path.join(output_path, cleaned_filename))
        custom_tools_logger.info('cleaned gaze output found in directory! skipping this step...')

        return cleaned_gaze

    else:
        # Get file names
        events_path = os.path.join(path, 'events')
        saccades_filename = [file for file in os.listdir(events_path) if 'saccades' in file and obs in file][0]
        blinks_filename = [file for file in os.listdir(events_path) if 'blinks' in file and obs in file][0]

        # Keep only the valid samples in band pass periods
        raw_samples_cols = ['Time', 'LX', 'LY', 'LPupil', 'RX', 'RY', 'RPupil', 'dots']  # nothing important in dots
        raw_samples_df = pd.read_csv(os.path.join(path, samples_filename), header=None, delim_whitespace=True)
        raw_samples_df.columns = raw_samples_cols
        raw_samples_dict = raw_samples_df.to_dict('records')  # convert to a list of dicts
        valid_samples_dict = [g for g in raw_samples_dict if g['LX'] != '.' and g['RX'] != '.']  # and keep valid data

        high_pass_samples_dict = []
        for sample in range(len(valid_samples_dict)):

            for interval in high_pass_intervals_ms:

                if interval[0] <= valid_samples_dict[sample]['Time'] <= interval[1]:  # restrict samples to band pass periods

                    high_pass_samples_dict += [valid_samples_dict[sample]]

        saccades_ar = np.load(os.path.join(events_path, saccades_filename), allow_pickle=True)
        blinks_ar = np.load(os.path.join(events_path, blinks_filename), allow_pickle=True)
        binocular_saccades_ar = [saccades_ar[i] for i in range(len(saccades_ar)) if 'start_end_time_ms_binocular' in saccades_ar[i]]
        buffered_saccades_ar = copy.deepcopy(binocular_saccades_ar)  # so far deepcopy seems to be the only solution
        buffered_blinks_ar = copy.deepcopy(blinks_ar)

        ## Add buffers to saccades and blinks
        buffer_from_saccade_ms = 20
        buffer_from_blink_ms = 50
        for j in range(len(buffered_saccades_ar)):
            buffered_saccades_ar[j]['start_end_time_ms_binocular'][0] -= buffer_from_saccade_ms
            buffered_saccades_ar[j]['start_end_time_ms_binocular'][1] += buffer_from_saccade_ms

        for k in range(len(buffered_blinks_ar)):
            buffered_blinks_ar[k][0] -= buffer_from_blink_ms
            buffered_blinks_ar[k][1] += buffer_from_blink_ms

        high_passed_samples_df = pd.DataFrame(high_pass_samples_dict)  # convert dicts back to df
        high_passed_samples_df[raw_samples_cols[0:6]] = high_passed_samples_df[raw_samples_cols[0:6]].apply(pd.to_numeric)  # convert to numeric just to be safe

        ## Remove buffered saccades and blinks from averaged gaze data =========================================================================================
        avg_gaze_df = pd.DataFrame()  # average gaze between the eyes in a new df
        avg_gaze_df['Time'] = high_passed_samples_df['Time']
        avg_gaze_df['Avg_X'] = high_passed_samples_df[['LX', 'RX']].mean(axis=1)
        avg_gaze_df['Avg_Y'] = high_passed_samples_df[['LY', 'RY']].mean(axis=1)

        rows_to_drop = pd.DataFrame()
        for buffer in buffered_saccades_ar:
            # note that the first time point of each saccade (and blinks below) is kept for later collation, so it's not dropped here
            around_this_saccade = avg_gaze_df[(avg_gaze_df['Time'] > buffer['start_end_time_ms_binocular'][0])
                                              & (avg_gaze_df['Time'] <= buffer['start_end_time_ms_binocular'][1])]
            rows_to_drop = pd.concat([rows_to_drop, around_this_saccade], axis=0)

        for buffer in buffered_blinks_ar:
            around_this_blink = avg_gaze_df[(avg_gaze_df['Time'] > buffer[0])
                                            & (avg_gaze_df['Time'] <= buffer[1])]
            rows_to_drop = pd.concat([rows_to_drop, around_this_blink], axis=0)  # find rows with time within the buffer range of blinks

        avg_gaze_df = avg_gaze_df.drop(rows_to_drop.index)  # drop'em!

        ## Organize output for gaze, saccades and blink that also retain trial info ============================================================================
        gaze_by_trial_df = pd.DataFrame()  # make a new df for gaze
        saccades_df = pd.DataFrame()  # make saccades (unbuffered) into df so that trial information is easier to recall later
        saccades_start_time = []
        saccades_end_time = []

        for sac in binocular_saccades_ar:
            saccades_start_time += [sac['start_end_time_ms_binocular'][0]]
            saccades_end_time += [sac['start_end_time_ms_binocular'][1]]

        # saccades_df = saccades_df.assign(T_Start=saccades_start_time, T_End=saccades_end_time)

        ## Collate gaze signals across the dropped displacements ===============================================================================================
        # 2025-07-25 currently the collated time is not needed any more as only the original time is needed for spline interpretation (cf. Aleshin et al., 2019)
        # 2025-07-28 fitness for spline interpolation aside, the generation of new time is now done on a per-trial basis as it should have been
        diff_all_trials = pd.DataFrame()
        saccade_gaps_df = pd.DataFrame()
        for seq in trial_sequence.index:
            trial_number = trial_sequence.loc[seq, 'Trial_Number']
            gaze_this_trial = avg_gaze_df[(avg_gaze_df['Time'] >= trial_sequence.loc[seq, 'Trial_Start_EyeLink'])
                                          & (avg_gaze_df['Time'] <= trial_sequence.loc[seq, 'Trial_End_EyeLink'])]

            if len(gaze_this_trial):
                new_times_ms = np.arange(gaze_this_trial.iloc[0]['Time'], gaze_this_trial.iloc[0]['Time'] + 2 * len(gaze_this_trial), 2)
                gaze_this_trial = gaze_this_trial.assign(Trial_Number=trial_number)
                gaze_this_trial = gaze_this_trial.assign(Collated_Time=new_times_ms)
                gaze_by_trial_df = pd.concat([gaze_by_trial_df, gaze_this_trial], axis=0)

                diff_this_trial = gaze_this_trial[['Time', 'Avg_X']].diff()  # get the listwise difference for every row
                diff_this_trial[['Trial_Number', 'Collated_Time']] = gaze_this_trial[['Trial_Number', 'Collated_Time']]
                # this allows us to match time points between the diff df and the avg df
                diff_all_trials = pd.concat([diff_all_trials, diff_this_trial], axis=0)

        displacement_threshold = np.percentile(abs(diff_all_trials['Avg_X'].dropna()), 99)  # get a displacement threshold from all gaze data
        saccade_gaps_df = diff_all_trials[diff_all_trials['Avg_X'].abs() > displacement_threshold]  # find gaps where saccades used to be
        saccade_gaps_df = saccade_gaps_df[saccade_gaps_df['Time'] > 2]
        # first_point_to_collate_ms = saccade_gaps_this_trial.iloc[0]['Collated_Time']  # to save the first smooth pursuit segment?
        # collated_gaze_df = gaze_by_trial_df[gaze_by_trial_df['Collated_Time'] < first_point_to_collate_ms]
        # collated_gaze_df = collated_gaze_df.assign(Collated_X=collated_gaze_df.loc[:, 'Avg_X'])  # check this to see if it is the same

        # TWO tricky things here:
        # 1) diff() returns ONLY row-wise differences such that diff row (n) = og row (n) - og row (n-1)
        # 2) adding/subtracting this difference affects the subsequent gaze positions; sign of the cumulative difference is not indicative of directionality
        shifted_gaze_df = pd.DataFrame()
        for trial in saccade_gaps_df['Trial_Number'].unique():

            gaze_this_trial = gaze_by_trial_df[gaze_by_trial_df['Trial_Number'] == trial]
            gaps_this_trial = saccade_gaps_df[saccade_gaps_df['Trial_Number'] == trial]

            for diff in range(len(gaps_this_trial)):

                if diff == 0:  # if this is the segment before the first gap
                    gaze_pre_gap = gaze_this_trial[gaze_this_trial.index < gaps_this_trial.iloc[diff].name]
                    gaze_post_gap = gaze_this_trial[(gaze_this_trial.index > gaps_this_trial.iloc[diff].name) &
                                                    (gaze_this_trial.index < gaps_this_trial.iloc[diff + 1].name)]

                elif diff == len(gaps_this_trial) - 1:  # if this is the segment after the last gap
                    gaze_pre_gap = gaze_this_trial[(gaze_this_trial.index < gaps_this_trial.iloc[diff].name) &
                                                   (gaze_this_trial.index > gaps_this_trial.iloc[diff - 1].name)]
                    gaze_post_gap = gaze_this_trial[gaze_this_trial.index > gaps_this_trial.iloc[-1].name]

                else:
                    gaze_pre_gap = gaze_this_trial[(gaze_this_trial.index < gaps_this_trial.iloc[diff].name) &
                                                   (gaze_this_trial.index > gaps_this_trial.iloc[diff - 1].name)]
                    gaze_post_gap = gaze_this_trial[(gaze_this_trial.index > gaps_this_trial.iloc[diff].name) &
                                                    (gaze_this_trial.index < gaps_this_trial.iloc[diff + 1].name)]

                pre_gap_data_to_fit = gaze_pre_gap.tail(int(len(gaze_pre_gap) * 0.5))
                post_gap_data_to_fit = gaze_post_gap.head(int(len(gaze_post_gap) * 0.5))

                if len(pre_gap_data_to_fit) > 1 and len(post_gap_data_to_fit) > 1:
                    time_combined = np.concatenate([pre_gap_data_to_fit['Time'], post_gap_data_to_fit['Time']])
                    pos_combined = np.concatenate([pre_gap_data_to_fit['Avg_X'], post_gap_data_to_fit['Avg_X']])

                    time_offset = time_combined.min()  # normalize time so that we don't end up with a tiny slope and a huge intercept
                    time_normalized = time_combined - time_offset

                    # Fit on normalized time
                    A = np.vstack([time_normalized, np.ones(len(time_normalized))]).T
                    slope, intercept_norm = np.linalg.lstsq(A, pos_combined, rcond=None)[0]

                    time_normalized = gaps_this_trial.iloc[diff]['Time'] - time_offset  # get normalized time in the same length as the post-gap segment
                    pred_offset = slope * time_normalized + intercept_norm
                    gaze_pre_gap['Shifted_X'] = gaze_pre_gap['Avg_X']
                    shifted_gaze_df = pd.concat([shifted_gaze_df, gaze_pre_gap], axis=0)

                    if len(gaze_post_gap):
                        gaze_post_gap['Shifted_X'] = gaze_post_gap['Avg_X'] - pred_offset
                        shifted_gaze_df = pd.concat([shifted_gaze_df, gaze_post_gap], axis=0)
                    else:
                        gaze_post_gap['Shifted_X'] = gaze_post_gap['Avg_X']

        # velocity_all_trials = []
        # custom_tools_logger.info('Saving plots for comparison...')
        for trial in trial_sequence['Trial_Number'].unique():

            gaze_this_trial = shifted_gaze_df[shifted_gaze_df['Trial_Number'] == trial]
            this_part = gaze_this_trial.head(round(len(gaze_this_trial) * 1 / 4))
        #
        #     velocity_this_trial = compute_velocity_from_smoothed_positions(gaze_this_trial)  # get instantenous velocity on a per-trial basis
        #
        #     if len(velocity_this_trial) > 1:
        #         velocity_all_trials += list(velocity_this_trial)
        #
            fig_name = '%s_%s_%s' % (obs, trial, 'shifted_gaze.pdf')

            fig, gaze_this_trial = plt.subplots(figsize=(27, 12), nrows=3)

            gaze_this_trial[0].plot(this_part['Time'], this_part['Avg_X'], c='k')
            gaze_this_trial[1].plot(this_part['Time'], this_part['Shifted_X'], c='k')
            gaze_this_trial[2].plot(this_part['Time'], this_part['Avg_Y'], c='k')

            gaze_this_trial[0].set_title('Uncollated Gaze', fontsize=20)
            gaze_this_trial[1].set_title('Shifted Gaze', fontsize=20)
            gaze_this_trial[2].set_title('Vertical Gaze', fontsize=20)

            for n in range(0, 3):
                gaze_this_trial[n].set_xlabel('Time', fontsize=18)
                gaze_this_trial[n].set_ylabel('Gaze', fontsize=18)
                customize_subplots(gaze_this_trial[n], lw=3, size=24)

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, fig_name), dpi=100, bbox_inches='tight')
            plt.close()

        # collated_gaze_df = collated_gaze_df.assign(Velocity=velocity_all_trials)
        # collated_gaze_df.to_csv(os.path.join(output_path, cleaned_filename), index=False)

    # return collated_gaze_df


def set_blinks_sacs_to_nan(path, obs, condition, output_path, samples_filename, high_pass_intervals_ms, trial_sequence, subfolder):
    """
	Reads in the raw sample Eyelink file, cleaned saccades and blinks to produce a cleaned dataframe for collated gaze positions. This function first averages
	horizontal gaze position between the eyes, and collates time so that there is no displacement in time. Then based on the cleaned saccades from
	eye_processing_tools.get_saccades() and interpolated blinks from eye_processing_tools.get_blinks_and_missing_data(), samples within 20 milliseconds
	of a saccade or 50 milliseconds of a blink are removed. Lastly, any displacement as a result of removing buffered saccades and blinks is collated such that
	the corresponding points in Eyelink time and horizontal positions were connected.

	Arguments:
	    path (string): absolute path to the folder where the event file and other related files are
	    obs (string): observer/participant number; note that this is almost never a float
	    condition (string): in the disparity experiments in 2025, condition is either 0 (report switches first) or 1 (report inversions first)
	    output_path (string): absolute path to the folder where any data output is stored
	    obs (string): string identifier for observer
	    samples_filename (string): string specifying the name of the samples asc file
	    high_pass_intervals_ms (list): periods to apply band pass filter to
	    trial_sequence (Pandas DataFrame): a df with block and trial order and number; both PsychoPy and Eyelink times are also included as separate columns
	    session (string): string specifying the order in which a given observer participated in the experiment conditions
	    subfolder (string): name of the subfolder where plots are saved for sanity checks

	Returns:
	    shifted_gaze_df (Pandas DataFrame): cleaned gaze data. Gaze positions from sample files were first filtered to only include data points within the high
	pass intervals (i.e. actual trials). Both horizontal and vertical gaze positions were averaged between the eyes. Avg_X values during saccades/blinks
	(including buffers) are set to NaN instead of being dropped.
            Time (numeric): EyeLink time in ms during the band pass periods
            Avg_X (numeric): raw horizontal gaze positions averaged between the eyes (NaN during artifacts)
            Avg_Y (numeric): raw vertical gaze positions averaged between the eyes
            Collated_Time (numeric): continuous time in ms after removing displacements
            Trial_Number (numeric): trial mark for each block (1-10)
            Shifted_X (numeric): horizontal gaze positions after correcting for displacement offsets

	"""

    custom_tools_logger.info('Cleaning gaze for observer ' + obs + '...')

    output_dir = os.path.join(output_path, subfolder)
    if subfolder not in os.listdir(output_path):
        os.mkdir(output_dir)

    cleaned_filename = obs + '_cleaned_gaze.csv'
    if cleaned_filename in os.listdir(output_path):

        cleaned_gaze = pd.read_csv(os.path.join(output_path, cleaned_filename))
        custom_tools_logger.info('cleaned gaze output found in directory! skipping this step...')

        return cleaned_gaze

    else:
        # Get file names
        events_path = os.path.join(path, 'events')
        saccades_filename = [file for file in os.listdir(events_path) if 'saccades' in file and obs in file][0]
        blinks_filename = [file for file in os.listdir(events_path) if 'blinks' in file and obs in file][0]

        # Keep only the valid samples in band pass periods
        raw_samples_cols = ['Time', 'LX', 'LY', 'LPupil', 'RX', 'RY', 'RPupil', 'dots']  # nothing important in dots
        raw_samples_df = pd.read_csv(os.path.join(path, samples_filename), header=None, delim_whitespace=True)
        raw_samples_df.columns = raw_samples_cols
        raw_samples_dict = raw_samples_df.to_dict('records')  # convert to a list of dicts
        valid_samples_dict = [g for g in raw_samples_dict if g['LX'] != '.' and g['RX'] != '.']  # and keep valid data

        high_pass_samples_dict = []
        for sample in range(len(valid_samples_dict)):

            for interval in high_pass_intervals_ms:

                if interval[0] <= valid_samples_dict[sample]['Time'] <= interval[1]:  # restrict samples to band pass periods

                    high_pass_samples_dict += [valid_samples_dict[sample]]

        saccades_ar = np.load(os.path.join(events_path, saccades_filename), allow_pickle=True)
        blinks_ar = np.load(os.path.join(events_path, blinks_filename), allow_pickle=True)
        binocular_saccades_ar = [saccades_ar[i] for i in range(len(saccades_ar)) if 'start_end_time_ms_binocular' in saccades_ar[i]]
        buffered_saccades_ar = copy.deepcopy(binocular_saccades_ar)  # so far deepcopy seems to be the only solution
        buffered_blinks_ar = copy.deepcopy(blinks_ar)

        ## Add buffers to saccades and blinks
        buffer_from_saccade_ms = 20
        buffer_from_blink_ms = 50
        for j in range(len(buffered_saccades_ar)):
            buffered_saccades_ar[j]['start_end_time_ms_binocular'][0] -= buffer_from_saccade_ms
            buffered_saccades_ar[j]['start_end_time_ms_binocular'][1] += buffer_from_saccade_ms

        for k in range(len(buffered_blinks_ar)):
            buffered_blinks_ar[k][0] -= buffer_from_blink_ms
            buffered_blinks_ar[k][1] += buffer_from_blink_ms

        high_passed_samples_df = pd.DataFrame(high_pass_samples_dict)  # convert dicts back to df
        high_passed_samples_df[raw_samples_cols[0:6]] = high_passed_samples_df[raw_samples_cols[0:6]].apply(pd.to_numeric)  # convert to numeric just to be safe

        ## Set Avg_X to NaN for buffered saccades and blinks instead of dropping rows =========================================================================================
        avg_gaze_df = pd.DataFrame()  # average gaze between the eyes in a new df
        avg_gaze_df['Time'] = high_passed_samples_df['Time']
        avg_gaze_df['Avg_X'] = high_passed_samples_df[['LX', 'RX']].mean(axis=1)
        avg_gaze_df['Avg_Y'] = high_passed_samples_df[['LY', 'RY']].mean(axis=1)

        # MODIFIED: Set Avg_X to NaN instead of dropping rows
        for buffer in buffered_saccades_ar:
            # Find rows within buffered saccade periods and set Avg_X to NaN
            saccade_mask = ((avg_gaze_df['Time'] > buffer['start_end_time_ms_binocular'][0]) &
                            (avg_gaze_df['Time'] <= buffer['start_end_time_ms_binocular'][1]))
            avg_gaze_df.loc[saccade_mask, 'Avg_X'] = np.nan

        for buffer in buffered_blinks_ar:
            # Find rows within buffered blink periods and set Avg_X to NaN
            blink_mask = ((avg_gaze_df['Time'] > buffer[0]) &
                          (avg_gaze_df['Time'] <= buffer[1]))
            avg_gaze_df.loc[blink_mask, 'Avg_X'] = np.nan

        ## Organize output for gaze, saccades and blink that also retain trial info ============================================================================
        gaze_by_trial_df = pd.DataFrame()  # make a new df for gaze
        saccades_df = pd.DataFrame()  # make saccades (unbuffered) into df so that trial information is easier to recall later
        saccades_start_time = []
        saccades_end_time = []

        for sac in binocular_saccades_ar:
            saccades_start_time += [sac['start_end_time_ms_binocular'][0]]
            saccades_end_time += [sac['start_end_time_ms_binocular'][1]]

        # saccades_df = saccades_df.assign(T_Start=saccades_start_time, T_End=saccades_end_time)

        ## Collate gaze signals across the NaN periods ===============================================================================================
        # MODIFIED: Updated comments to reflect NaN handling instead of dropped rows
        for seq in trial_sequence.index:
            trial_number = trial_sequence.loc[seq, 'Trial_Number']
            gaze_this_trial = avg_gaze_df[(avg_gaze_df['Time'] >= trial_sequence.loc[seq, 'Trial_Start_EyeLink'])
                                          & (avg_gaze_df['Time'] <= trial_sequence.loc[seq, 'Trial_End_EyeLink'])]

            if len(gaze_this_trial):
                new_times_ms = np.arange(gaze_this_trial.iloc[0]['Time'], gaze_this_trial.iloc[0]['Time'] + 2 * len(gaze_this_trial), 2)
                gaze_this_trial = gaze_this_trial.assign(Trial_Number=trial_number)
                gaze_this_trial = gaze_this_trial.assign(Collated_Time=new_times_ms)
                gaze_by_trial_df = pd.concat([gaze_by_trial_df, gaze_this_trial], axis=0)

        gaze_by_trial_df.to_csv(os.path.join(output_path, cleaned_filename), index=False)

    return gaze_by_trial_df

        # # MODIFIED: Find NaN gaps instead of displacement-based gaps
        # nan_gaps_df = pd.DataFrame()
        # for trial in gaze_by_trial_df['Trial_Number'].unique():
        #     gaze_this_trial = gaze_by_trial_df[gaze_by_trial_df['Trial_Number'] == trial]
        #
        #     # Find transitions from valid to NaN and from NaN to valid
        #     is_nan = gaze_this_trial['Avg_X'].isna()
        #     nan_starts = gaze_this_trial[~is_nan.shift(1, fill_value=False) & is_nan]  # Start of NaN periods
        #     nan_ends = gaze_this_trial[is_nan.shift(1, fill_value=False) & ~is_nan]  # End of NaN periods (start of valid data)
        #
        #     # Create gap entries for each NaN period end (where we need to correct offset)
        #     for _, nan_end_row in nan_ends.iterrows():
        #         gap_entry = pd.DataFrame({
        #             'Time': [nan_end_row['Time']],
        #             'Avg_X': [np.nan],  # This will be ignored in gap processing
        #             'Trial_Number': [trial],
        #             'Collated_Time': [nan_end_row['Collated_Time']]
        #         }, index=[nan_end_row.name])
        #         nan_gaps_df = pd.concat([nan_gaps_df, gap_entry], axis=0)
        #
        # # TWO tricky things here:
        # # 1) We now identify gaps by NaN transitions instead of large differences
        # # 2) Linear fitting must handle NaN values appropriately
        # shifted_gaze_df = pd.DataFrame()
        #
        # for trial in nan_gaps_df['Trial_Number'].unique():
        #     gaze_this_trial = gaze_by_trial_df[gaze_by_trial_df['Trial_Number'] == trial]
        #     gaps_this_trial = nan_gaps_df[nan_gaps_df['Trial_Number'] == trial].sort_index()
        #
        #     if len(gaps_this_trial) == 0:
        #         # No gaps in this trial, just copy data with Shifted_X = Avg_X
        #         gaze_this_trial = gaze_this_trial.copy()
        #         gaze_this_trial['Shifted_X'] = gaze_this_trial['Avg_X']
        #         shifted_gaze_df = pd.concat([shifted_gaze_df, gaze_this_trial], axis=0)
        #         continue
        #
        #     for diff in range(len(gaps_this_trial)):
        #         if diff == 0:  # if this is the segment before the first gap
        #             gaze_pre_gap = gaze_this_trial[gaze_this_trial.index < gaps_this_trial.iloc[diff].name]
        #             if diff + 1 < len(gaps_this_trial):
        #                 gaze_post_gap = gaze_this_trial[(gaze_this_trial.index >= gaps_this_trial.iloc[diff].name) &
        #                                                 (gaze_this_trial.index < gaps_this_trial.iloc[diff + 1].name)]
        #             else:
        #                 gaze_post_gap = gaze_this_trial[gaze_this_trial.index >= gaps_this_trial.iloc[diff].name]
        #
        #         elif diff == len(gaps_this_trial) - 1:  # if this is the segment after the last gap
        #             gaze_pre_gap = gaze_this_trial[(gaze_this_trial.index < gaps_this_trial.iloc[diff].name) &
        #                                            (gaze_this_trial.index >= gaps_this_trial.iloc[diff - 1].name)]
        #             gaze_post_gap = gaze_this_trial[gaze_this_trial.index >= gaps_this_trial.iloc[diff].name]
        #
        #         else:
        #             gaze_pre_gap = gaze_this_trial[(gaze_this_trial.index < gaps_this_trial.iloc[diff].name) &
        #                                            (gaze_this_trial.index >= gaps_this_trial.iloc[diff - 1].name)]
        #             gaze_post_gap = gaze_this_trial[(gaze_this_trial.index >= gaps_this_trial.iloc[diff].name) &
        #                                             (gaze_this_trial.index < gaps_this_trial.iloc[diff + 1].name)]
        #
        #         # MODIFIED: Filter out NaN values before fitting
        #         pre_gap_valid = gaze_pre_gap.dropna(subset=['Avg_X'])
        #         post_gap_valid = gaze_post_gap.dropna(subset=['Avg_X'])
        #
        #         pre_gap_data_to_fit = pre_gap_valid.tail(int(len(pre_gap_valid) * 0.5)) if len(pre_gap_valid) > 0 else pd.DataFrame()
        #         post_gap_data_to_fit = post_gap_valid.head(int(len(post_gap_valid) * 0.5)) if len(post_gap_valid) > 0 else pd.DataFrame()
        #
        #         # Process pre-gap segment
        #         gaze_pre_gap = gaze_pre_gap.copy()
        #         gaze_pre_gap['Shifted_X'] = gaze_pre_gap['Avg_X']  # Default: no shift
        #         shifted_gaze_df = pd.concat([shifted_gaze_df, gaze_pre_gap], axis=0)
        #
        #         # Calculate offset correction if we have sufficient valid data
        #         if len(pre_gap_data_to_fit) > 1 and len(post_gap_data_to_fit) > 1:
        #             time_combined = np.concatenate([pre_gap_data_to_fit['Time'], post_gap_data_to_fit['Time']])
        #             pos_combined = np.concatenate([pre_gap_data_to_fit['Avg_X'], post_gap_data_to_fit['Avg_X']])
        #
        #             time_offset = time_combined.min()  # normalize time so that we don't end up with a tiny slope and a huge intercept
        #             time_normalized = time_combined - time_offset
        #
        #             # Fit on normalized time
        #             A = np.vstack([time_normalized, np.ones(len(time_normalized))]).T
        #             slope, intercept_norm = np.linalg.lstsq(A, pos_combined, rcond=None)[0]
        #
        #             time_normalized_gap = gaps_this_trial.iloc[diff]['Time'] - time_offset  # get normalized time for the gap
        #             pred_offset = slope * time_normalized_gap + intercept_norm
        #
        #             # Apply offset correction to post-gap segment
        #             gaze_post_gap = gaze_post_gap.copy()
        #             gaze_post_gap['Shifted_X'] = gaze_post_gap['Avg_X'] - pred_offset
        #         else:
        #             # Insufficient data for fitting, use original values
        #             gaze_post_gap = gaze_post_gap.copy()
        #             gaze_post_gap['Shifted_X'] = gaze_post_gap['Avg_X']
        #
        #         # Only add post-gap data if this is the last gap or we're processing segments correctly
        #         if diff == len(gaps_this_trial) - 1:
        #             shifted_gaze_df = pd.concat([shifted_gaze_df, gaze_post_gap], axis=0)
        #
        # # Handle trials with no gaps at all
        # trials_with_gaps = set(nan_gaps_df['Trial_Number'].unique()) if len(nan_gaps_df) > 0 else set()
        # all_trials = set(gaze_by_trial_df['Trial_Number'].unique())
        # trials_without_gaps = all_trials - trials_with_gaps
        #
        # for trial in trials_without_gaps:
        #     gaze_this_trial = gaze_by_trial_df[gaze_by_trial_df['Trial_Number'] == trial].copy()
        #     gaze_this_trial['Shifted_X'] = gaze_this_trial['Avg_X']
        #     shifted_gaze_df = pd.concat([shifted_gaze_df, gaze_this_trial], axis=0)
        #
        # # Sort by time to ensure proper ordering
        # shifted_gaze_df = shifted_gaze_df.sort_values(['Trial_Number', 'Time']).reset_index(drop=True)
        #
        # # Save plots for comparison (keeping original plotting structure)
        # custom_tools_logger.info('Saving plots for comparison...')
        # for trial in trial_sequence['Trial_Number'].unique():
        #     if trial in shifted_gaze_df['Trial_Number'].values:
        #         gaze_this_trial = shifted_gaze_df[shifted_gaze_df['Trial_Number'] == trial]
        #         this_part = gaze_this_trial.head(round(len(gaze_this_trial) * 1 / 4))
        #
        #         fig_name = '%s_%s_%s' % (obs, trial, 'shifted_gaze.pdf')
        #
        #         fig, axes = plt.subplots(figsize=(27, 12), nrows=3)
        #
        #         # OPTIMIZATION SUGGESTION: Could use subplots with shared x-axis for better alignment
        #         axes[0].plot(this_part['Time'], this_part['Avg_X'], c='k', alpha=0.7, label='Original (with NaN)')
        #         axes[1].plot(this_part['Time'], this_part['Shifted_X'], c='k', label='Shifted')
        #         axes[2].plot(this_part['Time'], this_part['Avg_Y'], c='k', label='Vertical')
        #
        #         axes[0].set_title('Original Gaze (NaN for artifacts)', fontsize=20)
        #         axes[1].set_title('Shifted Gaze', fontsize=20)
        #         axes[2].set_title('Vertical Gaze', fontsize=20)
        #
        #         for n in range(0, 3):
        #             axes[n].set_xlabel('Time', fontsize=18)
        #             axes[n].set_ylabel('Gaze', fontsize=18)
        #             customize_subplots(axes[n], lw=3, size=24)
        #
        #         plt.tight_layout()
        #         plt.savefig(os.path.join(output_dir, fig_name), dpi=100, bbox_inches='tight')
        #         plt.close()
        #
        # # Save cleaned data
        # shifted_gaze_df.to_csv(os.path.join(output_path, cleaned_filename), index=False)
        # custom_tools_logger.info('Gaze cleaning with NaN handling complete for observer ' + str(obs))

        # return shifted_gaze_df