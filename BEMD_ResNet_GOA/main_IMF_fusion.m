close all;
clear;
clc;

addpath(genpath(cd));

%% =========================================================
% LOAD TWO RGB IMAGES
% ==========================================================

[file1, path1] = uigetfile({'*.jpg;*.png;*.tif;*.bmp'}, ...
    'Select First RGB Image');

[file2, path2] = uigetfile({'*.jpg;*.png;*.tif;*.bmp'}, ...
    'Select Second RGB Image');

img1 = imread(fullfile(path1,file1));
img2 = imread(fullfile(path2,file2));

%% Resize if needed

if size(img1,1) ~= size(img2,1) || ...
   size(img1,2) ~= size(img2,2)

    img2 = imresize(img2,[size(img1,1) size(img1,2)]);

end

%% Convert to double

img1 = im2double(img1);
img2 = im2double(img2);

%% =========================================================
% SHOW INPUTS
% ==========================================================

figure('Name','Input Images');

subplot(1,2,1);
imshow(img1);
title('Input Image 1');

subplot(1,2,2);
imshow(img2);
title('Input Image 2');

%% =========================================================
% RGB → YCbCr
% ==========================================================

ycbcr1 = rgb2ycbcr(img1);
ycbcr2 = rgb2ycbcr(img2);

%% Extract Channels

Y1  = ycbcr1(:,:,1);
Cb1 = ycbcr1(:,:,2);
Cr1 = ycbcr1(:,:,3);

Y2  = ycbcr2(:,:,1);
Cb2 = ycbcr2(:,:,2);
Cr2 = ycbcr2(:,:,3);

%% =========================================================
% SHOW Y CHANNELS
% ==========================================================

figure('Name','Y Channel');

subplot(1,2,1);
imshow(Y1,[]);
title('Y Channel Image1');

subplot(1,2,2);
imshow(Y2,[]);
title('Y Channel Image2');

%% =========================================================
% BEMD DECOMPOSITION
% ==========================================================

fprintf('\n');
fprintf('====================================\n');
fprintf('EXTRACTING IMFs USING BEMD\n');
fprintf('====================================\n');

imf1 = bemd(Y1);
imf2 = bemd(Y2);

%% =========================================================
% SHOW IMFs OF IMAGE 1
% ==========================================================

figure('Name','Image1 IMFs');

for k = 1:4

    figure;

    imshow(imf1(:,:,k),[]);

    title(['Image1 IMF ',num2str(k)]);
   % imwrite(imf1(:,:,k),['Image1 IMF ',num2str(k),'.png']);

end

%% =========================================================
% SHOW IMFs OF IMAGE 2
% ==========================================================



for k = 1:4
    figure;
    imshow(imf2(:,:,k),[]);
    title(['Image2 IMF ',num2str(k)]);
   % imwrite(imf1(:,:,k),['Image2 IMF ',num2str(k),'.png']);
end

%% =========================================================
% LOAD CNN NETWORK
% ==========================================================

%net = vgg19;
%layerName = 'conv1_1';

net = resnet50;
layerName = 'conv1';

%net = googlenet;
%layerName = 'conv1-7x7_s2';

%% =========================================================
% FUSE FIRST 3 IMFs USING CNN FEATURES
% ==========================================================

fprintf('\n');
fprintf('====================================\n');
fprintf('CNN FEATURE BASED IMF FUSION\n');
fprintf('====================================\n');

fused_imfs = zeros(size(Y1,1),size(Y1,2),3);

for k = 1:3

    fprintf('Processing IMF %d...\n',k);

    %% IMF Pair

    A = imf1(:,:,k);
    B = imf2(:,:,k);

    %% Small normalization ONLY for CNN

    A1 = mat2gray(A);
    B1 = mat2gray(B);

    %% Convert to RGB for CNN

    A_rgb = cat(3,A1,A1,A1);
    B_rgb = cat(3,B1,B1,B1);

    %% Create CNN Input Stack

    I = zeros(size(A_rgb,1), ...
              size(A_rgb,2), ...
              3,2);

    I(:,:,:,1) = A_rgb;
    I(:,:,:,2) = B_rgb;

    %% =====================================================
    % CNN FEATURE WEIGHTS
    % ======================================================

    [W_CNN,CNN_Image] = cnnFeatures_newnew(I,net,layerName);
  
    %% Convert Weight Maps

    W1 = rgb2gray(W_CNN(:,:,:,1));
    W2 = rgb2gray(W_CNN(:,:,:,2));

    %% Normalize Weights

    W1 = W1 ./ (W1 + W2 + eps);
    W2 = W2 ./ (W1 + W2 + eps);

    %% Smooth Weights

    W1 = imgaussfilt(W1,2);
    W2 = imgaussfilt(W2,2);

    %% =====================================================
    % SHOW WEIGHTS
    % ======================================================
figure;imshow(W1);
figure;imshow(W2)
    %% =====================================================
    % WEIGHTED IMF FUSION
    % ======================================================

    fused_imfs(:,:,k) = W1 .* A + W2 .* B;

    %% Show Fused IMF

    figure;

    imshow(fused_imfs(:,:,k),[]);

    title(['Fused IMF ',num2str(k)]);
    %imwrite(fused_imfs(:,:,k),['Fused IMF ',num2str(k),'.png']);
end

%% =========================================================
% HIGH FREQUENCY RECONSTRUCTION
% ==========================================================

fprintf('\n');
fprintf('Combining High Frequency IMFs...\n');

detail_fused = fused_imfs(:,:,1) + ...
               fused_imfs(:,:,2) + ...
               fused_imfs(:,:,3);

%% Normalize only once

detail_fused = mat2gray(detail_fused);

figure;

imshow(detail_fused,[]);

title('High Frequency Fused');
%imwrite(detail_fused,'detailfused.png');
%% =========================================================
% LOW FREQUENCY FUSION (IMF-4)
% ==========================================================

fprintf('\n');
fprintf('GOA BASED LOW FREQUENCY FUSION...\n');

low1 = imf1(:,:,4);
low2 = imf2(:,:,4);

%% GOA Objective

entropyObj = @(w) ...
    -entropy(mat2gray(w(1)*low1 + w(2)*low2));

%% GOA PARAMETERS

SearchAgents = 8;
Max_iter = 20;

lb = [0 0];
ub = [1 1];

dim = 2;

%% RUN GOA

try

    [bestScore,bestPos] = GOA( ...
        SearchAgents,...
        Max_iter,...
        lb,...
        ub,...
        dim,...
        entropyObj);

catch

    bestPos = [0.7 0.3];

end

%% Weights

w1 = bestPos(1);
w2 = 1 - w1;

fprintf('GOA Weights:\n');
fprintf('w1 = %.4f\n',w1);
fprintf('w2 = %.4f\n',w2);

%% Low Frequency Fusion

low_fused = w1*low1 + w2*low2;

%% Optional Sharpening

low_fused = imsharpen(low_fused);

%% Show Low Frequency Fusion

figure;

imshow(low_fused,[]);

title('Low Frequency Fused');
%imwrite(low_fused,'lowfused.png');
%% =========================================================
% FINAL Y CHANNEL
% ==========================================================

fprintf('\n');
fprintf('Generating Final Y Channel...\n');

Final_Y = detail_fused + low_fused;

%% IMPORTANT

Final_Y = mat2gray(Final_Y);

figure;

imshow(Final_Y,[]);

title('Final Y Channel');

%% =========================================================
% COLOR CHANNEL FUSION
% ==========================================================

fprintf('\n');
fprintf('Fusing Color Channels...\n');

Cb_fused = (Cb1 + Cb2)/2;
Cr_fused = (Cr1 + Cr2)/2;

%% =========================================================
% RECONSTRUCT FINAL RGB IMAGE
% ==========================================================

Final_YCbCr = zeros(size(img1));

Final_YCbCr(:,:,1) = Final_Y;
Final_YCbCr(:,:,2) = Cb_fused;
Final_YCbCr(:,:,3) = Cr_fused;

%% Convert Back to RGB

Final_RGB = ycbcr2rgb(Final_YCbCr);

%% Clip values

Final_RGB = min(max(Final_RGB,0),1);

%% =========================================================
% FINAL OUTPUT
% ==========================================================

figure('Name','FINAL RGB FUSED IMAGE');

imshow(Final_RGB);
imwrite(Final_RGB,'lakef.png');

%% =========================================================
% SAVE OUTPUT
% ==========================================================
%imwrite(Final_RGB,'damf.png');
matrices_new(rgb2gray(Final_RGB),rgb2gray(img1),rgb2gray(img2));
fprintf('\n');
fprintf('====================================\n');
fprintf('RGB IMAGE FUSION COMPLETED\n');
fprintf('====================================\n');
fprintf('Image Saved Successfully\n');
fprintf('====================================\n');

