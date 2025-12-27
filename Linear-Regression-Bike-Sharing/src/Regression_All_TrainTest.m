clc;
clear;
close all;
%% 1. Load Dataset
data = readtable('day.csv');
% انتخاب ویژگی‌ها و هدف
X = data{:, {'temp','hum','windspeed'}};
Y = data.cnt;
%% 2. تقسیم داده به Train و Test
n = size(X,1);
idx = randperm(n);  % ترتیب تصادفی ردیف‌ها
train_size = round(0.7 * n);

X_train = X(idx(1:train_size), :);
Y_train = Y(idx(1:train_size));

X_test = X(idx(train_size+1:end), :);
Y_test = Y(idx(train_size+1:end));

%% 3. اضافه کردن ترم بایاس
X_train = [ones(size(X_train,1),1) X_train];
X_test  = [ones(size(X_test,1),1)  X_test];

%% 4. محاسبه ضرایب (OLS) روی Train
beta = (X_train' * X_train) \ (X_train' * Y_train);

b0 = beta(1);
b1 = beta(2);
b2 = beta(3);
b3 = beta(4);
fprintf('Model Coefficients (Matrix Form, Train):\n');
fprintf('b0 = %.4f\n', b0);
fprintf('b1 = %.4f\n', b1);
fprintf('b2 = %.4f\n', b2);
fprintf('b3 = %.4f\n', b3);

%% 5. پیش‌بینی
Y_pred_train = X_train * beta;
Y_pred_test  = X_test  * beta;

% پیش‌بینی روی کل داده (بدون تقسیم)
X_all = [ones(n,1) X]; 
Y_pred_all = X_all * beta;

%% 6. محاسبه MSE
MSE_train = mean((Y_train - Y_pred_train).^2);
MSE_test  = mean((Y_test  - Y_pred_test ).^2);
MSE_all   = mean((Y - Y_pred_all).^2);

fprintf('\nMean Squared Error:\n');
fprintf('Train MSE: %.4f\n', MSE_train);
fprintf('Test MSE : %.4f\n', MSE_test);
fprintf('All Data MSE: %.4f\n', MSE_all);

%% 7. نمایش نتایج نموداری
figure;
plot(Y, 'b', 'LineWidth', 1.5); hold on;            % مقادیر واقعی کل داده
plot(Y_pred_all, 'r--', 'LineWidth', 1.5);          % پیش‌بینی کل داده
legend('Real Output (All)', 'Predicted Output (All)');
xlabel('Sample Index');
ylabel('Bike Count');
title('Linear Regression (Matrix Solution) - All Data');
grid on;

figure;
plot(Y_train, 'b', 'LineWidth', 1.5); hold on;
plot(Y_pred_train, 'r--', 'LineWidth', 1.5);
legend('Real Output (Train)', 'Predicted Output (Train)');
xlabel('Sample Index');
ylabel('Bike Count');
title('Linear Regression - Train Data');
grid on;

figure;
plot(Y_test, 'b', 'LineWidth', 1.5); hold on;
plot(Y_pred_test, 'r--', 'LineWidth', 1.5);
legend('Real Output (Test)', 'Predicted Output (Test)');
xlabel('Sample Index');
ylabel('Bike Count');
title('Linear Regression - Test Data');
grid on;
