clear, clc
load("C:\Users\mmerino1\Downloads\checker2.mat")
%%
% Get data dimensions
[dim1, dim2, dim3] = size(iqdata);  % 128 x 128 x 925

% Preallocate filtered data
iqdata_filtered = zeros(size(iqdata), 'like', iqdata);

% Apply Hilbert-based negative frequency suppression along 3rd dimension
for i = 1:dim1
    for j = 1:dim2
        signal = squeeze(iqdata(i, j, :));
        
        % FFT
        N = length(signal);
        S = fft(signal);
        
        % Zero out negative frequencies
        % FFT structure: [DC, pos freq, Nyquist, neg freq]
        % Keep DC and positive frequencies, zero negative frequencies
        H = zeros(N, 1);
        H(1) = 1;                           % DC
        H(2:floor(N/2)) = 2;                % Positive frequencies (doubled to preserve energy)
        if mod(N,2) == 0
            H(N/2+1) = 1;                   % Nyquist (if N is even)
        end
        % Negative frequencies remain 0
        
        % Apply filter
        S_filtered = S .* H;
        
        % Back to time domain
        iqdata_filtered(i, j, :) = ifft(S_filtered);
    end
end

% --- Plot spectra before and after ---
figure('Position', [100 100 1200 500]);

% Select a sample pixel to display
px_i = round(dim1/2);
px_j = round(dim2/2);

% Extract time series for this pixel
signal_original = squeeze(iqdata(px_i, px_j, :));
signal_filtered = squeeze(iqdata_filtered(px_i, px_j, :));

% Calculate FFTs for plotting
N = dim3;
freq = (-N/2:N/2-1) * (fs/N);

% Original spectrum
fft_original = fftshift(fft(signal_original));
power_original = 20*log10(abs(fft_original) + eps);

% Filtered spectrum
fft_filtered = fftshift(fft(signal_filtered));
power_filtered = 20*log10(abs(fft_filtered) + eps);

% Plot original spectrum
subplot(1,2,1);
plot(freq/1e6, power_original);
hold on;
xline(0, 'g--', 'LineWidth', 1.5);
grid on;
xlabel('Frequency (MHz)');
ylabel('Power (dB)');
title(sprintf('Original IQ Spectrum (pixel [%d,%d])', px_i, px_j));

% Shade negative frequencies
ylims = ylim;
patch([freq(1)/1e6 freq(1)/1e6 0 0], [ylims(1) ylims(2) ylims(2) ylims(1)], ...
    'r', 'FaceAlpha', 0.15, 'EdgeColor', 'none');
legend('Original', 'Baseband (fd)', 'f < fd (to remove)');

% Plot filtered spectrum
subplot(1,2,2);
plot(freq/1e6, power_filtered, 'b');
hold on;
xline(0, 'g--', 'LineWidth', 1.5);
grid on;
xlabel('Frequency (MHz)');
ylabel('Power (dB)');
title(sprintf('Filtered IQ Spectrum - Negative Freq Removed (pixel [%d,%d])', px_i, px_j));
legend('Filtered', 'Baseband (fd)');

% Display info
fprintf('Single-Sideband Filter:\n');
fprintf('Baseband = fd = %.2f MHz\n', fd/1e6);
fprintf('Removed: all negative frequencies (f < fd in original signal)\n');
fprintf('Kept: all positive frequencies (f > fd in original signal)\n');
fprintf('Data size: %d x %d x %d\n', dim1, dim2, dim3);


%%
iqdata = iqdata_filtered;
save("C:\Users\mmerino1\Downloads\checker2_filtered.mat",...
    "dsf","elpos","fd","fs","iqdata","t","t0")
