function seg = generate_segment(label, n, seed)
%GENERATE_SEGMENT One labelled window of synthetic sensor data.
%   Channels: exhaust temperature (degC), intake pressure (kPa),
%   vibration (mm/s), sampled at 10 Hz. Fault patterns are injected on
%   top of a healthy operating point. Mirror of the Python generator in
%   ../python/condition_monitor.py (same magnitudes, same signatures).
    if nargin < 2, n = 100; end
    if nargin < 3, seed = 0; end
    rng(seed);
    fs = 10;
    t = (0:n-1) / fs;
    baseline = struct( ...
        'temperature_c',  [420.0, 3.0], ...
        'pressure_kpa',   [210.0, 1.5], ...
        'vibration_mm_s', [2.2,   0.25]);
    channels = fieldnames(baseline);
    seg = struct('label', label);
    for i = 1:numel(channels)
        ch = channels{i};
        mu = baseline.(ch)(1); sigma = baseline.(ch)(2);
        seg.(ch) = mu + 0.4 * sigma * sin(2*pi*0.05*t) ...
                   + sigma * randn(1, n);
    end
    switch label
        case 'healthy'
            % no injection
        case 'thermal_drift'
            % fouling / cooling degradation: +38 degC ramp over window
            seg.temperature_c = seg.temperature_c + linspace(0, 38, n);
        case 'pressure_spike'
            % transient over-pressure events (valve sticking)
            idx = 0:n-1;
            for centre = [25, 60, 85]
                seg.pressure_kpa = seg.pressure_kpa ...
                    + 26.0 * exp(-0.5 * ((idx - centre) / 2.0).^2);
            end
        case 'bearing_wear'
            % rising vibration energy + 3 Hz tonal component
            ramp = linspace(1.0, 3.2, n);
            seg.vibration_mm_s = seg.vibration_mm_s .* ramp ...
                + 1.1 * sin(2*pi*3.0*t) .* ramp;
        case 'stuck_sensor'
            seg.temperature_c = repmat(421.3, 1, n);
        otherwise
            error('generate_segment:unknownLabel', ...
                  'unknown label %s', label);
    end
end
