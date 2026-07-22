function [W_CNN,CNN_Image] = cnnFeatures_newnew(I,net,layerName)

%% Convert image to double
I = im2double(I);

%% Convert grayscale to RGB
if ndims(I)==2
    I = repmat(I,[1 1 3]);
elseif size(I,3)==1
    I = repmat(I(:,:,1),[1 1 3]);
elseif size(I,3)>3
    I = I(:,:,1:3);
end

%% Original image size
[h,w,~] = size(I);

%% Network input size
inputSize = net.Layers(1).InputSize;

%% Resize for CNN
I_resized = imresize(I,inputSize(1:2));

%% ResNet expects single precision
I_resized = im2single(I_resized);

%% CNN Features
feat = activations(net,I_resized,layerName,'OutputAs','channels');

feat = double(feat);

%% Number of feature maps
numFeature = size(feat,3);

%% Allocate
CNN_Image = zeros(h,w,numFeature);

%% Resize feature maps back to original image size
for i=1:numFeature

    CNN_Image(:,:,i)=imresize(feat(:,:,i),[h w]);

end

%% Normalize each feature map
for i=1:numFeature

    CNN_Image(:,:,i)=mat2gray(CNN_Image(:,:,i));

end

%% Weight map (average of all feature maps)
W_CNN = mean(CNN_Image,3);

W_CNN = mat2gray(W_CNN);

end