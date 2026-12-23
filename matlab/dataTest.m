clear, clc
load("data/1420.mat")

% In file: dsf, elpos [3xnR], fd, fs, iqdata, t, t0
% Used: iqdata, t0, fs, fd, elpos

% iqdata: nT x nR x nt
% t0: start time in us 

%%
env = db(squeeze(iqdata(64,:,:)))';
x = elpos(1,:);
t = (0:size(env,1))/fs;
z = (t+t0)*1540/2;


figure, imagesc(x*1e3, z*1e3, env)
axis image
ylim([z(1)*1000,30])

%% =========================== YL ===================================
clear, clc
load("C:\Users\mmerino1\Downloads\Ref_A_plane_5_L115.mat")
%%
env = db(squeeze(iqdata(64,:,:)))';
x = elpos(1,:);
t = (0:size(env,1))/fs;
z = (t+t0)*1540/2;


figure, imagesc(x*1e3, z*1e3, env)
axis image
ylim([z(1)*1000,30])

%%
reordered = permute(iqdata, [3 2 1]);
spectrumIq = mean(abs(fft(reordered)), [2,3]);

figure,
plot(spectrumIq)


%% ====================== CHALLENGE ===========================
clear, clc
load("S:\CHALLENGE\Reference_Data\Group_A\L11-5v\Ref_A_plane_1_L115.mat")
% load("S:\CHALLENGE\Reference_Data\Group_A\L7-4\Ref_A_plane_1_L74.mat")
% load("S:\CHALLENGE\Dataset_300_L115_B.mat")

%%
elpos = zeros(3,length(trans_info.element_locations));
elpos(1,:) =  trans_info.element_locations/1e3;
fc = trans_info.fc * 1e6;
fs = trans_info.fs * 1e6;
t0 = -trans_info.time_vec(1);
fd = fc;

%%
reordered = permute(rf_data, [3 2 1]);
spectrumIq = mean(abs(fft(reordered)), [2,3]);
fAxis = (0:size(reordered,1)-1)'/size(reordered,1)*fs;

downsampleFactor = 3;
figure,
plot(fAxis/1e6,db(spectrumIq))
hold on
xline(fc/1e6)
xline(fc/1e6 + fs/downsampleFactor/2e6)
xline(fc/1e6 - fs/downsampleFactor/2e6)
hold off
grid on

%%
t = (0:size(reordered,1)-1)'/fs;
carrier = exp(-2j * pi * fd * t);
modulatedSignal = reordered .* carrier;

[b,a] = butter(4,1/downsampleFactor);
filteredSignal = filtfilt(b,a,modulatedSignal)*downsampleFactor;
iqdata = downsample(filteredSignal,downsampleFactor);

spectrumIq = mean(abs(fft(iqdata)), [2,3]);
fAxis = (0:size(spectrumIq,1)-1)'/size(spectrumIq,1)*fs;
figure,
plot(fAxis/1e6,db(spectrumIq))
grid on

iqdata = permute(iqdata, [2 3 1]);
fs = fs/downsampleFactor;
dsf = downsampleFactor;
%%
env = db(squeeze(iqdata(64,:,:)))';
x = elpos(1,:);
t = (0:size(env,1))/fs;
z = (t+t0)*1540/2;

figure, imagesc(x*1e3, z*1e3, env)
axis image
ylim([z(1)*1000,30])

%%
iqdata = iqdata(:,:,1:800);
save('Ref_A_plane_1_L115.mat','iqdata', 't0', 'fs', 'fd', 'elpos','t','dsf')