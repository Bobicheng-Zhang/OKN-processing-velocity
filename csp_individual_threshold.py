#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 8 15:14:06 2025

@author: Beau Zhang
Try a velocity-based method for detecting perceptual switches in OKN data similar to that used in Aleshin et al. (2019)
"""


import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator


def estimate_okn_velocity(time_ref, pos_ref, velocity_window_ms=200, sampling_rate=500):
    """
    Estimate stable velocity for OKN extrapolation using multiple approaches

    Parameters:
    - time_ref: Reference time points near boundary
    - pos_ref: Reference position points
    - velocity_window_ms: Time window for velocity estimation
    - sampling_rate: Data sampling rate

    Returns:
    - estimated_velocity: Robust velocity estimate in pixels/ms
    - velocity_confidence: Measure of velocity stability
    """

    if len(time_ref) < 3:
        # Fallback to a simple two-point estimate
        if len(time_ref) >= 2:
            return (pos_ref[-1] - pos_ref[0]) / (time_ref[-1] - time_ref[0]), 0.5
        else:
            return 0.0, 0.0

    ## Never tried this before but point-to-point velocities might work here
    point_velocities = []
    for i in range(1, len(time_ref)):
        dt = time_ref[i] - time_ref[i - 1]
        dp = pos_ref[i] - pos_ref[i - 1]
        if dt > 0:
            vel = dp / dt  # pixels/ms
            point_velocities.append(vel)

    if len(point_velocities) == 0:
        return 0.0, 0.0

    # should get rid of some outliers
    if len(point_velocities) >= 3:
        q25, q75 = np.percentile(point_velocities, [25, 75])
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr

        filtered_velocities = [v for v in point_velocities if lower_bound <= v <= upper_bound]

        if len(filtered_velocities) > 0:
            point_velocities = filtered_velocities

    ## Try the good'ol windowed estimates
    window_velocities = []
    window_samples = int(velocity_window_ms * sampling_rate / 1000)

    for i in range(window_samples, len(time_ref)):
        start_idx = max(0, i - window_samples)
        dt = time_ref[i] - time_ref[start_idx]
        dp = pos_ref[i] - pos_ref[start_idx]
        if dt > 0:
            vel = dp / dt
            window_velocities.append(vel)

    ## Try linear regression which should in theory be the most stable long-term estimate
    if len(time_ref) >= 5:
        # Fit line through recent data points
        A = np.vstack([time_ref, np.ones(len(time_ref))]).T
        try:
            slope, intercept = np.linalg.lstsq(A, pos_ref, rcond=None)[0]
            regression_velocity = slope  # This is the velocity in pixels/ms
        except:
            regression_velocity = np.median(point_velocities)
    else:
        regression_velocity = np.median(point_velocities)

    # Combine estimates with weights based on data quality
    all_estimates = []
    weights = []

    if len(point_velocities) > 0:
        all_estimates.append(np.median(point_velocities))
        weights.append(0.3)

    if len(window_velocities) > 0:
        all_estimates.append(np.median(window_velocities))
        weights.append(0.3)

    all_estimates.append(regression_velocity)
    weights.append(0.4)

    weights = np.array(weights)
    weights = weights / np.sum(weights)  # Normalize

    final_velocity = np.average(all_estimates, weights=weights)

    return final_velocity


def spline_interpolation(gaze_data, n_splines=1000, subsample_factor=0.01, boundary_trim_ms=100, velocity_window_ms=200, max_extrapolation_ms=100,
                         sampling_rate=500):

    """
    Complete pipeline: robust splines + velocity-based extrapolation for OKN
    This functions performs a shape-preserving, piecewise-cubic, Hermite-interpolating polynomial (PCHIP) spline interpolation to the collated gaze data
    (output from custom_gaze_cleaning in disparity tools), based on the methodology used in Aleshin et al. (2019).
    """

    time = gaze_data['Time'].values
    position = gaze_data['Avg_X'].values


    # Clean up data
    valid_mask = ~(np.isnan(time) | np.isnan(position))
    time_clean = time[valid_mask]
    position_clean = position[valid_mask]

    if len(time_clean) < 10:
        print("ERROR: Insufficient valid data")
        return None

    # Define interpolation region (trimmed boundaries)
    # 2025-07-31 Note that the boundary trimming here is to deal with some issues with initial and end data points
    trim_start = time_clean[0] + boundary_trim_ms
    trim_end = time_clean[-1] - boundary_trim_ms
    interp_mask = (time >= trim_start) & (time <= trim_end)
    time_interp = time[interp_mask]

    print(f"Interpolation region: {len(time_interp)}/{len(time)} points")

    position_splines = []
    successful_splines = 0

    for i in range(n_splines):
        n_samples = max(int(len(time_clean) * subsample_factor), 10)

        if n_samples >= len(time_clean):
            indices = np.arange(len(time_clean))
        else:
            # Always include boundaries + random interior
            boundary_points = 2
            interior_samples = max(0, n_samples - boundary_points)

            if interior_samples > 0:
                interior_indices = np.random.choice(np.arange(1, len(time_clean) - 1),
                                                    min(interior_samples, len(time_clean) - 2),
                                                    replace=False)
                indices = np.concatenate([[0], interior_indices, [len(time_clean) - 1]])
                indices = np.sort(indices)
            else:
                indices = np.array([0, len(time_clean) - 1])

        sub_time = time_clean[indices]
        sub_position = position_clean[indices]

        if len(np.unique(sub_time)) > 3:
            try:
                interpolator = PchipInterpolator(sub_time, sub_position)
                interpolated_position = interpolator(time_interp)

                # Velocity sanity check
                dt = np.diff(time_interp)
                if len(dt) > 0:
                    velocities = np.diff(interpolated_position) / dt
                    max_reasonable_vel = 1.0  # pix/ms; oddly, observers' individual velocities seem to not correlate that strongly with the physical stimulus

                    if np.max(np.abs(velocities)) < max_reasonable_vel:
                        position_splines.append(interpolated_position)
                        successful_splines += 1
            except:
                continue

    if len(position_splines) == 0:
        print("ERROR: No successful splines")
        return None

    position_splines = np.array(position_splines)

    spline_result = {
        'trial': gaze_data['Trial_Number'].values[0],
        'time': time_interp,
        'position_median': np.median(position_splines, axis=0),
        'position_lower': np.percentile(position_splines, 2.5, axis=0),
        'position_upper': np.percentile(position_splines, 97.5, axis=0),
        'n_successful_splines': successful_splines
    }

    print(f"Successful splines: {successful_splines}/{n_splines}")

    return spline_result


def compute_velocity_from_splines_with_extrapolation(interpolation_result, sampling_rate=500):
    """
    Compute velocity from extrapolated spline results
    """

    time = interpolation_result['time']
    dt = 1.0 / sampling_rate

    # Calculate velocities
    velocity_median = np.gradient(interpolation_result['position_median']) / dt
    velocity_lower = np.gradient(interpolation_result['position_lower']) / dt
    velocity_upper = np.gradient(interpolation_result['position_upper']) / dt

    return {
        'trial': interpolation_result['trial'],
        'time': time,
        'position_median': interpolation_result['position_median'],
        'position_lower': interpolation_result['position_lower'],
        'position_upper': interpolation_result['position_upper'],
        'velocity_median': velocity_median,
        'velocity_lower': velocity_lower,
        'velocity_upper': velocity_upper,
        'velocity_confidence_interval': velocity_upper - velocity_lower,
        'extrapolation_info': interpolation_result.get('extrapolation_info', {})
    }


def detect_switches_based_on_midpoint(velocity_result, velocity_threshold, sampling_rate=500):
    """
    Detect perceptual switches using midpoints between confirmed dominance periods:
    - The velocity crossing that the original authors used doesn't work with a sfm stimulus because of an inherently larger number of zero-crossings
    - Only transitions BETWEEN dominance states count as perceptual switches
    - Transitions to/from uncertain states are tracked but not counted as switches
    - Conclusive dominance requires ENTIRE confidence interval to cross threshold
    - MODIFIED 2025-07-29: Switches are marked at the midpoint between opposite dominance periods

    Parameters:
    - velocity_result: Output from compute_velocity_from_splines
    - vel_threshold_pix_per_ms: Velocity threshold (Aleshin used ±0.1)
    - sampling_rate: Sampling rate in Hz

    Returns:
    - Dictionary with switches, percepts, and dominance periods
    """

    if velocity_result is None:
        return None

    time = velocity_result['time']
    vel_median = velocity_result['velocity_median']
    vel_lower = velocity_result['velocity_lower']
    vel_upper = velocity_result['velocity_upper']

    if type(velocity_threshold) == list:
        positive_threshold = velocity_threshold[0]
        negative_threshold = velocity_threshold[1]
    else:
        positive_threshold = velocity_threshold
        negative_threshold = velocity_threshold

    print(f"\n=== Switch detection via velocity crossing ===")
    print(f"Velocity threshold: {positive_threshold} and {negative_threshold} pix/s")
    print(f"Data points: {len(time)}")

    # Assign dominance to each state if they are clearly moving in one direction
    states = []
    for i in range(len(time)):
        ci_above_upper = (vel_lower[i] > positive_threshold and vel_upper[i] > positive_threshold)
        ci_below_lower = (vel_lower[i] < negative_threshold and vel_upper[i] < negative_threshold)

        if ci_above_upper:
            states.append('rightward')
        elif ci_below_lower:
            states.append('leftward')
        else:
            states.append('transition')

    # Now find switches - only between different dominance states
    switches = []
    switch_percepts = []
    last_dominance = None  # track the last conclusive dominance state
    last_dominance_end_idx = None  # track the index where the last dominance period ended

    for i in range(len(states)):
        current_state = states[i]

        if current_state in ['rightward', 'leftward']:  # if this is a dominance period

            # Check if this is the first sample of this dominance period
            is_start_of_dominance = (i == 0 or states[i - 1] != current_state)

            if is_start_of_dominance and last_dominance is not None and last_dominance != current_state:
                # This is a switch between opposite dominance states
                # Find the end of the last dominance period
                if last_dominance_end_idx is not None:
                    # The switch time is the midpoint between the two dominance periods
                    last_dominance_end_time = time[last_dominance_end_idx]
                    current_dominance_start_time = time[i]
                    crossing_time = (last_dominance_end_time + current_dominance_start_time) / 2.0

                    switches.append(crossing_time)
                    switch_percepts.append(1 if current_state == 'rightward' else -1)

            # Update last dominance state
            last_dominance = current_state

        else:  # In transition state
            # If we're leaving a dominance state, record when it ended
            if i > 0 and states[i - 1] in ['rightward', 'leftward']:
                last_dominance_end_idx = i - 1

    # Convert to arrays
    switch_times = np.array(switches)
    switch_percepts = np.array(switch_percepts)

    print(f"Perceptual switches detected: {len(switches)}")
    if len(switches) > 0:
        n_rightward_switches = np.sum(switch_percepts == 1)
        n_leftward_switches = np.sum(switch_percepts == -1)
        print(f"  Switches to rightward: {n_rightward_switches}")
        print(f"  Switches to leftward: {n_leftward_switches}")

    # Analyze complete dominance periods between switches
    dominance_periods = []

    # Find continuous dominance periods
    current_period_start = None
    current_period_state = None

    for i, state in enumerate(states):
        if state in ['rightward', 'leftward']:
            if current_period_state != state:
                # End previous period if it exists
                if current_period_start is not None:
                    dominance_periods.append({
                        'start_time': time[current_period_start],
                        'end_time': time[i - 1] if i > 0 else time[i],
                        'duration': time[i - 1] - time[current_period_start] if i > 0 else 0,
                        'percept': 1 if current_period_state == 'rightward' else -1
                    })

                # Start new period
                current_period_start = i
                current_period_state = state
        else:
            # In transition - end current period if it exists
            if current_period_start is not None:
                dominance_periods.append({
                    'start_time': time[current_period_start],
                    'end_time': time[i - 1] if i > 0 else time[i],
                    'duration': time[i - 1] - time[current_period_start] if i > 0 else 0,
                    'percept': 1 if current_period_state == 'rightward' else -1
                })
                current_period_start = None
                current_period_state = None

    # Handle final period
    if current_period_start is not None:
        dominance_periods.append({
            'start_time': time[current_period_start],
            'end_time': time[-1],
            'duration': time[-1] - time[current_period_start],
            'percept': 1 if current_period_state == 'rightward' else -1
        })

    # Find transition periods (gaps between dominance periods)
    transition_periods = []
    for i in range(len(dominance_periods) - 1):
        end_current = dominance_periods[i]['end_time']
        start_next = dominance_periods[i + 1]['start_time']

        if start_next > end_current:
            transition_periods.append({
                'start_time': end_current,
                'end_time': start_next,
                'duration': start_next - end_current
            })

    print(f"Dominance periods found: {len(dominance_periods)}")
    print(f"Transition periods found: {len(transition_periods)}")

    return {
        'switch_times': switch_times,
        'switch_percepts': switch_percepts,  # Only actual perceptual switches
        'all_states': states,  # Complete state sequence for visualization
        'dominance_periods': dominance_periods,
        'transition_periods': transition_periods,
        'velocity_data': velocity_result,
        'parameters': {
            'vel_threshold_pix_per_ms': velocity_threshold,
            'positive_threshold_pix_per_s': positive_threshold,
            'negative_threshold_pix_per_s': negative_threshold
        }
    }


def analyze_single_trial(gaze_data, condition, plot=True, output_path=None, subfolder=None):
    """
    Updated analysis function using velocity-based extrapolation
    """
    all_results = {}
    save_subfolder = os.path.join(output_path, subfolder)

    if subfolder not in os.listdir(output_path):
        os.makedirs(save_subfolder)

    for trial in gaze_data['Trial_Number'].unique():

        gaze_data_this_trial = gaze_data.query('Trial_Number == @trial')
        save_path = os.path.join(save_subfolder, f"{trial}_velocity_switches.pdf")

        result = spline_interpolation(
            gaze_data_this_trial,
            n_splines=1000,
            subsample_factor=0.01,
            boundary_trim_ms=100,  # Trim boundaries for spline interpolation
            velocity_window_ms=200,  # Window for velocity estimation
            max_extrapolation_ms=100,  # Maximum extrapolation distance
            sampling_rate=500
        )

        if result is None:
            return None

        velocity_result = compute_velocity_from_splines_with_extrapolation(result, sampling_rate=500)

        if trial % 2 != 0:
            v_thres_pix_s = np.percentile(velocity_result['velocity_median'], 90) # spontaneous_thresholds
        else:
            v_thres_pix_s = np.percentile(velocity_result['velocity_median'], 90) # simulated_threshold


        switch_result = detect_switches_based_on_midpoint(velocity_result, v_thres_pix_s, sampling_rate=500)
        if plot:
            plot_spline_velocity_switches(gaze_data_this_trial, result, velocity_result, switch_result, v_thres_pix_s, save_path)

        # all_results[trial] = {'trial': trial, 'spline_result': result, 'velocity_result': velocity_result, 'switch_result': switch_result}
        all_results[trial] = {'trial': trial, 'switch_result': switch_result}

    return all_results


def plot_spline_velocity_switches(gaze_data, spline_result, velocity_result, switch_result, threshold, save_path=None):
    """
    Plot velocity data with Aleshin-style switch detection visualization
    """

    if velocity_result is None:
        return None

    if type(threshold) == list:
        positive_threshold = threshold[0]
        negative_threshold = threshold[1]
    else:
        positive_threshold = threshold
        negative_threshold = threshold

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [2, 2, 1]})

    time = velocity_result['time']
    vel_median = velocity_result['velocity_median']
    vel_lower = velocity_result['velocity_lower']
    vel_upper = velocity_result['velocity_upper']

    ax1 = axes[0]

    ax1.plot(gaze_data['Time'], gaze_data['Avg_X'], 'gray', alpha=0.5,
             linewidth=1, label='Collated gaze')

    if spline_result:
        # Plot interpolated position with confidence interval
        ax1.fill_between(spline_result['time'],
                         spline_result['position_lower'],
                         spline_result['position_upper'],
                         alpha=0.3, color='k', label='95% CI')
        ax1.plot(spline_result['time'], spline_result['position_median'],
                 'k-', linewidth=1, label='Median interpolated position')

    ax1.set_ylabel('Arbitrary Position (pixels)')
    ax1.set_title('Spline Interpolation')
    ax1.legend()
    # ax1.grid(True, alpha=0.3)

    # Plot 2: Velocity with confidence intervals and exact thresholds
    ax2 = axes[1]
    switch_times = switch_result['switch_times']
    switch_percepts = switch_result['switch_percepts']

    # Shade confidence interval
    ax2.fill_between(time, vel_lower, vel_upper, alpha=0.3, color='green',
                     label='95% Confidence Interval')

    # Plot median velocity
    ax2.plot(time, vel_median, 'g-', linewidth=1, label='Median velocity')

    # Add threshold lines
    ax2.axhline(y=positive_threshold, color='red', linestyle='--', alpha=0.8, label='Threshold (pix/s): ' + str(np.round(threshold, 1)))
    ax2.axhline(y=negative_threshold, color='red', linestyle='--', alpha=0.8)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.6)

    for switch_time, percept in zip(switch_times, switch_percepts):
        color = 'k' if percept == 1 else 'k'
        ax2.axvline(x=switch_time, color=color, alpha=0.8, linewidth=1,
                    label='Switch' if switch_time == switch_times[0] else "")

    ax2.set_yticks(np.arange(-200, 201, 100))
    ax2.set_ylim(-225, 225)
    ax2.set_ylabel('Velocity (pix/s)')
    ax2.set_title('Switches detected: ' + str(len(switch_result['switch_times'])))
    ax2.legend()
    # ax2.grid(True, alpha=0.3)

    # Plot 3: State sequence (for visualization)
    ax3 = axes[2]

    # Color-code the complete state sequence
    states = switch_result['all_states']
    state_colors = {'rightward': 'cyan', 'leftward': 'magenta', 'transition': 'lightgray'}

    for i in range(len(time) - 1):
        color = state_colors[states[i]]
        alpha = 0.6 if states[i] != 'transition' else 0.3
        ax3.axvspan(time[i], time[i + 1], color=color, alpha=alpha)

    # Mark switches on state plot too
    for switch_time in switch_times:
        ax3.axvline(x=switch_time, color='black', linewidth=1, alpha=1)

    ax3.set_ylabel('Perceptual State')
    ax3.set_title('Cyan: Right, Magenta: Left, Gray: Intermediate (Black lines: Switches)')
    ax3.set_ylim(-1, 1)
    # ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=50, bbox_inches='tight')
        plt.close()




