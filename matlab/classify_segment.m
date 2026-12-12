function label = classify_segment(seg, baseline, zThreshold)
%CLASSIFY_SEGMENT Baseline z-score detector + signature classification.
%   BASELINE is a struct per channel/feature with [mean, std] fitted on
%   healthy windows (see run_demo.m). A window is anomalous when any
%   tracked feature deviates by more than ZTHRESHOLD baseline std-devs;
%   the fault type follows the signature rules (frozen channel, vibration
%   energy rise, pressure peak-to-peak, temperature slope).
    if nargin < 3, zThreshold = 6.0; end
    channels = {'temperature_c', 'pressure_kpa', 'vibration_mm_s'};
    tracked = {'mean', 'std', 'peak_to_peak', 'slope_per_sample'};
    feats = struct(); z = struct();
    for i = 1:numel(channels)
        ch = channels{i};
        feats.(ch) = window_features(seg.(ch));
        for j = 1:numel(tracked)
            fn = tracked{j};
            mu = baseline.(ch).(fn)(1);
            sd = max(baseline.(ch).(fn)(2), 1e-9);
            z.(ch).(fn) = (feats.(ch).(fn) - mu) / sd;
        end
    end
    for i = 1:numel(channels)
        if feats.(channels{i}).std < 1e-6
            label = 'stuck_sensor'; return;
        end
    end
    anomalous = false;
    for i = 1:numel(channels)
        for j = 1:numel(tracked)
            if abs(z.(channels{i}).(tracked{j})) > zThreshold
                anomalous = true;
            end
        end
    end
    if ~anomalous
        label = 'healthy'; return;
    end
    if z.vibration_mm_s.std > zThreshold
        label = 'bearing_wear';
    elseif z.pressure_kpa.peak_to_peak > zThreshold
        label = 'pressure_spike';
    elseif z.temperature_c.slope_per_sample > zThreshold
        label = 'thermal_drift';
    else
        label = 'thermal_drift';  % fallback, refined in Python mirror
    end
end
