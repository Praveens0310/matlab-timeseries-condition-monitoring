function f = window_features(x, fs)
%WINDOW_FEATURES Time- and frequency-domain features for one window.
%   Returns mean, std, RMS, peak-to-peak, least-squares slope per
%   sample, and dominant frequency (FFT peak, DC excluded).
    if nargin < 2, fs = 10; end
    x = double(x(:)');
    n = numel(x);
    f.mean = mean(x);
    f.std = std(x, 1);                    % population std, as in Python
    f.rms = sqrt(mean(x.^2));
    f.peak_to_peak = max(x) - min(x);
    p = polyfit(0:n-1, x, 1);
    f.slope_per_sample = p(1);
    spectrum = abs(fft(x - mean(x)));
    half = spectrum(2:floor(n/2)+1);      % exclude DC
    [~, k] = max(half);
    f.dominant_freq_hz = k * fs / n;
end
