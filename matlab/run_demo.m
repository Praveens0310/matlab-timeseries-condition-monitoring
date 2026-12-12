%RUN_DEMO Fit the healthy baseline and evaluate on held-out windows.
%   Synthetic data only. Prints per-class recall and overall accuracy.
%   NOTE: authored in MATLAB syntax; logic verified via the Python
%   mirror in ../python (10/10 unit tests), not executed in MATLAB.
clear; clc;
channels = {'temperature_c', 'pressure_kpa', 'vibration_mm_s'};
tracked = {'mean', 'std', 'peak_to_peak', 'slope_per_sample'};

% --- fit baseline on 60 healthy windows ---
baseline = struct();
for i = 1:numel(channels)
    ch = channels{i};
    for j = 1:numel(tracked)
        vals = zeros(1, 60);
        for s = 1:60
            seg = generate_segment('healthy', 100, 1000 + s);
            f = window_features(seg.(ch));
            vals(s) = f.(tracked{j});
        end
        baseline.(ch).(tracked{j}) = [mean(vals), std(vals, 1)];
    end
end

% --- evaluate on fresh seeds, 40 windows per class ---
labels = {'healthy', 'thermal_drift', 'pressure_spike', ...
          'bearing_wear', 'stuck_sensor'};
correct = 0; total = 0;
for i = 1:numel(labels)
    hits = 0;
    for s = 1:40
        seg = generate_segment(labels{i}, 100, 420000 + s);
        pred = classify_segment(seg, baseline, 6.0);
        hits = hits + strcmp(pred, labels{i});
    end
    fprintf('%-16s recall %.3f\n', labels{i}, hits / 40);
    correct = correct + hits; total = total + 40;
end
fprintf('overall accuracy %.3f (%d/%d)\n', correct / total, correct, total);
