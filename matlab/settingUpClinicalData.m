% Script to test on sample image my IQ data beamformers

clear, clc, close all
addpath(genpath('matlab'))
processedDir = fullfile("results","exploration");
mkdir(processedDir)

%% Hyperparameters
% Grid
zLimits = [6e-3, 20e-3];
xLimits = [-15e-3, 1e-3];
ppw = 2;

% Hyperparameter
regParam = -10; %[dB]
fNumber  = 1.0;
maxElemAperture = 128;

% Imaging range
dynRangeDas = [-50,0];

% Sample selection
patient = "P221";
orientation = "RAD";

%% Selecting sample
% Opening table
samplesTable = readtable(fullfile("data","allCasesSeno.xlsx"), ...
    Sheet="path", ReadRowNames=false, TextType="string");

% Match patient format
samplesTable.patient = "P" + num2str(samplesTable.patient,"%.03d");
samplesTable.mass = "m" + samplesTable.mass;

% Select sample
samplesTable = samplesTable(samplesTable.patient == patient & ...
    samplesTable.orientation == orientation, :);

% File management
iFile = 1;
sampleInfo = samplesTable(iFile,:);
framePath = fullfile(sampleInfo.fullPath);
imageName = sampleInfo.patient+ "-" + sampleInfo.mass + "-" + ...
    sampleInfo.orientation;
disp("==============================================")
disp("Processing sample: "+imageName)

%% Load file
[F, channelData] = formatSenoData(framePath, ...
    formatVersion=sampleInfo.formatVersion, ...
    view=sampleInfo.orientationName);
channelData = channelData(1:size(channelData,1)/2,:,:); % Cropping for speed

%% Refocus
disp("  Refocusing with regParam = " + regParam + " dB...")
tic
[rfDecoded, Fnew] = decodeTransmit(channelData, F, ...
    'regParam', db2mag(regParam));
toc

%% ======================================================================= %%
%% Creating grid
% Grid
zLimits = [6e-3, 20e-3];
xLimits = [-16e-3, 1e-3];
ppw = 3;

wvln = F.c / F.fc;
dr = wvln / ppw;
z = (zLimits(1):dr:zLimits(2))';
x = xLimits(1):dr*2:xLimits(2);
zmm = z*1000;
xmm = x*1000;

%% IQ test
[iqDecoded,Fiq] = chan2iq(rfDecoded, Fnew, bandwidth=10e6);

%% DAS
txAperture = dynamicAperture(x, z, Fnew.elePos, fNumber, maxElemAperture);
rxAperture = dynamicAperture(x, z, Fnew.elePos, fNumber, maxElemAperture);
tic
delayedIq = delaySingleElementIqGpu(iqDecoded, Fiq, x, z, txAperture);
toc
dasCrisp = squeeze(sum(delayedIq.*rxAperture,3));
bModeIq = getBmode(dasCrisp);

figure('Position',[100,100,500,400]), 
imagesc(xmm,zmm, bModeIq, dynRangeDas)
axis image
colormap gray
title('DAS B-mode')
colorbar

%%
nChannels = 192;
iqdata = iqDecoded(:,1:nChannels,1:nChannels);
t0 = 0;
fs = F.fs;
fd = F.fc; 
elpos = F.elePos(1:nChannels,:);

%%
save(fullfile("data",strrep(imageName,'-','_')+"_IQ"), "iqDecoded","Fiq")
