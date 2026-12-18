clc;
clear all;
close all;

% Read original yielding data
Original_Yielding = readtable('Original Yielding.xlsx');
Original_Yielding = table2array(Original_Yielding);  % Convert to numeric matrix

% Get size from an example file
example_data = readmatrix('a_pred_0.txt');
[num_rows, num_cols] = size(example_data);

% Preallocate
data_pred = zeros(num_rows, num_cols, 6);
data_true = zeros(num_rows, num_cols, 6);

% Loop over folds
for i = 0:5
    filename_pred = sprintf('a_pred_%d.txt', i);
    filename_true = sprintf('a_true_%d.txt', i);
    
    pred = readmatrix(filename_pred);
    true = readmatrix(filename_true);
    
    % Eliminate negative predictions
    pred(pred < 0) = 0;

    % Get corresponding block from original data
    idx_start = i * 115 + 20;
    idx_end = (i + 1) * 115;
    oy_block = Original_Yielding(idx_start:idx_end, :);

    % Zero-out where original yield is 0
    pred(oy_block == 0) = 0;
    true(oy_block == 0) = 0;

    % Store into 3D matrices
    data_pred(:,:,i+1) = pred;
    data_true(:,:,i+1) = true;
end

% Temporal average
Annual_pred = zeros(1,6);
Annual_true = zeros(1,6);
for i = 1:6
    Annual_pred(i) = mean(data_pred(:,:,i), 'all', 'omitnan');
    Annual_true(i) = mean(data_true(:,:,i), 'all', 'omitnan');
end

% Compute performance metrics on annual series
R = corr(Annual_true', Annual_pred', 'rows', 'complete');
NRMSE = sqrt(mean((Annual_true - Annual_pred).^2)) / mean(Annual_true);
NSE = 1 - sum((Annual_pred - Annual_true).^2) / sum((Annual_true - mean(Annual_true)).^2);

% Plot time series
years = 2008:2013;
figure;
plot(years, Annual_true, '-o', 'LineWidth', 2, 'DisplayName', 'True Yielding');
hold on;
plot(years, Annual_pred, '-s', 'LineWidth', 2, 'DisplayName', 'Predicted Yielding');
xlabel('Year');
ylabel('Yielding (kg/ha)');
title('(B) Annual True vs Predicted Yielding (2008–2013)');
legend('Location', 'best');
grid on;

% Force x-axis ticks at 1-unit steps
xticks(years);

% Add metrics to the plot
text(years(1)+0.2, max(Annual_true)*0.9, ...
    sprintf('R = %.2f\nNRMSE = %.2f\nNSE = %.2f', R, NRMSE, NSE), ...
    'FontSize', 12);

%% Scatter plot of all data points
data_true_all = data_true(:);
data_pred_all = data_pred(:);

% Remove NaNs and zero entries
valid_idx = ~isnan(data_true_all) & ~isnan(data_pred_all);
data_true_all = data_true_all(valid_idx);
data_pred_all = data_pred_all(valid_idx);

% Compute metrics on all points
R_all = corr(data_true_all, data_pred_all, 'rows', 'complete');
NRMSE_all = sqrt(mean((data_true_all - data_pred_all).^2)) / mean(data_true_all);
NSE_all = 1 - sum((data_pred_all - data_true_all).^2) / sum((data_true_all - mean(data_true_all)).^2);

figure;
scatter(data_true_all, data_pred_all, 40, 'filled')
xlabel('True Yielding (kg/ha)')
ylabel('Predicted Yielding (kg/ha)')
title('(A) Scatter Plot: Predicted vs True Yielding')
grid on;
axis square;

% Add 1:1 reference line
hold on;
max_val = max([data_true_all; data_pred_all]);
plot([0 max_val], [0 max_val], 'k--', 'LineWidth', 1.3)

% Annotate plot with metrics
text(0.05 * max_val, 0.90 * max_val, sprintf('R = %.2f', R_all), 'FontSize', 12)
text(0.05 * max_val, 0.83 * max_val, sprintf('NRMSE = %.2f', NRMSE_all), 'FontSize', 12)
text(0.05 * max_val, 0.76 * max_val, sprintf('NSE = %.2f', NSE_all), 'FontSize', 12)
