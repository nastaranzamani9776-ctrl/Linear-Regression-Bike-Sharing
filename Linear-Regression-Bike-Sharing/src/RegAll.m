clc;
clear;
close all;
%% 1. Load Dataset
data = readtable('day.csv');  % فایل day.csv
% انتخاب ستون‌های ویژگی و هدف
X = data{:, {'temp','hum','windspeed'}};
Y = data.cnt;
%% 2. اضافه کردن ترم بایاس (b0)
X = [ones(size(X,1),1) X];  % ماتریس X به شکل [1, x1, x2, x3]
%% 3. محاسبه ماتریسی بتاها (OLS)
beta = (X' * X) \ (X' * Y);
b0 = beta(1);
b1 = beta(2);
b2 = beta(3);
b3 = beta(4);

fprintf('Model Coefficients (Matrix Form):\n');
fprintf('b0 = %.4f\n', b0);
fprintf('b1 = %.4f\n', b1);
fprintf('b2 = %.4f\n', b2);
fprintf('b3 = %.4f\n', b3);

%% 4. پیش‌بینی کل Y با ماتریس
Y_pred = X * beta;
%% 5. محاسبه MSE
MSE = mean((Y - Y_pred).^2);
fprintf('Mean Squared Error (MSE): %.4f\n', MSE);
%% 6. نمایش نتایج
figure;
plot(Y, 'b', 'LineWidth', 1.5);
hold on;
plot(Y_pred, 'r--', 'LineWidth', 1.5);
legend('Real Output','Predicted Output');
xlabel('Sample Index');
ylabel('Bike Count');
title('Linear Regression (Matrix Solution)');
grid on;
