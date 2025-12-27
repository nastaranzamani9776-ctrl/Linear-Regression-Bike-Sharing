clc;
clear;
close all;
%% 1. Load Dataset
data = readtable('day.csv'); % فایل day.csv
% انتخاب 3 ویژگی و ستون هدف
X = data{:, {'temp','hum','windspeed'}};
Y = data.cnt;  % تعداد کل دوچرخه‌ها

%% 2. Split Data (70% Train - 30% Test)
n = size(X,1);
idx = randperm(n);
train_size = round(0.7 * n);

X_train = X(idx(1:train_size), :);
Y_train = Y(idx(1:train_size));

X_test = X(idx(train_size+1:end), :);
Y_test = Y(idx(train_size+1:end));

%% 3. Add Bias Term (b0)
X_train = [ones(size(X_train,1),1) X_train];
X_test  = [ones(size(X_test,1),1)  X_test];
%% 4. Training Phase (Least Squares)
beta = (X_train' * X_train) \ (X_train' * Y_train);

b0 = beta(1);
b1 = beta(2);
b2 = beta(3);
b3 = beta(4);

fprintf('Model Coefficients:\n');
fprintf('b0 = %.4f\n', b0);
fprintf('b1 = %.4f\n', b1);
fprintf('b2 = %.4f\n', b2);
fprintf('b3 = %.4f\n', b3);

%% 5. Testing Phase
Y_pred = X_test * beta;
%% 6. Model Evaluation
MSE = mean((Y_test - Y_pred).^2);
fprintf('Mean Squared Error (MSE): %.4f\n', MSE);
%% 7. Plot Results
figure;
plot(Y_test, 'b', 'LineWidth', 1.5);
hold on;
plot(Y_pred, 'r--', 'LineWidth', 1.5);
legend('Real Output','Predicted Output');
xlabel('Sample Index');
ylabel('Bike Count');
title('Linear Regression Test Results (Bike Sharing)');
grid on;
