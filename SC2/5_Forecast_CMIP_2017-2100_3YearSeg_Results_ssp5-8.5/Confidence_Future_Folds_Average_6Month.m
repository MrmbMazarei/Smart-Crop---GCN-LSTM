clc
clear all
close all

% =========================================================
% Main parent folder containing Seg1 to Seg28
% =========================================================
parent_folder = 'C:\UCONN\Ethiopia\4.Paper 1\SC2\5_Forecast_CMIP_2017-2100_3YearSeg_Results_ssp5-8.5';

% =========================================================
% Initialize parameters
% =========================================================
seg_range = 1:28;
fold_range = 0:5;

actual_months = 3:8;
n_months = length(actual_months);

region_names = {'NE', 'NM', 'NW', 'SE', 'SM', 'SW'};

lat_col = 14;
lon_col = 15;

block_size = 115;

% =========================================================
% Loop through all segments
% =========================================================
for seg_num = seg_range

    seg_name = sprintf('Seg%d', seg_num);
    seg_folder = fullfile(parent_folder, seg_name);

    if ~exist(seg_folder, 'dir')
        warning('Segment folder not found: %s. Skipping.', seg_folder);
        continue;
    end

    % Years for this segment
    years = 2017 + 3*(seg_num - 1) : 2017 + 3*seg_num - 1;

    fprintf('\n====================================================\n');
    fprintf('Processing %s\n', seg_name);
    fprintf('Years: %d to %d\n', years(1), years(end));
    fprintf('====================================================\n');

    % =====================================================
    % Read and concatenate regional Excel files for this Seg
    % =====================================================
    all_region_data = [];

    for k = 1:length(region_names)

        region = region_names{k};
        region_file = fullfile(seg_folder, sprintf('%s_Ethiopia.xls', region));

        if isfile(region_file)

            region_matrix = readmatrix(region_file);
            all_region_data = [all_region_data; region_matrix];

            fprintf('Loaded and appended file: %s\n', region_file);

        else
            warning('File %s not found. Skipping.', region_file);
        end
    end

    if isempty(all_region_data)
        warning('No regional Excel files found for %s. Skipping this segment.', seg_name);
        continue;
    end

    % =====================================================
    % Extract coordinates
    % =====================================================
    if size(all_region_data, 2) >= max(lat_col, lon_col)

        coordinates = all_region_data(:, [lat_col, lon_col]);

    else
        warning('Not enough columns in regional data for %s. Skipping.', seg_name);
        continue;
    end

    % =====================================================
    % Read mask from this Seg folder
    % =====================================================
    mask_file = fullfile(seg_folder, 'Mask_Zero.xlsx');

    if ~isfile(mask_file)
        warning('Mask file not found for %s: %s. Skipping this segment.', ...
            seg_name, mask_file);
        continue;
    end

    maskTable = readtable(mask_file);

    % =====================================================
    % Loop through all folds inside this segment
    % =====================================================
    for selected_fold = fold_range

        fprintf('\n------------------------------------\n');
        fprintf('Processing %s - Fold %d\n', seg_name, selected_fold);
        fprintf('------------------------------------\n');

        output_folder = fullfile(seg_folder, sprintf('Fold_%d', selected_fold));

        if ~exist(output_folder, 'dir')
            mkdir(output_folder);
        end

        avg_all_months = [];

        % =================================================
        % Load fold predictions from this Seg folder
        % =================================================
        for jj = 1:n_months

            j = actual_months(jj);

            forecast_file = fullfile(seg_folder, ...
                sprintf('Forecast_%d_%d.txt', selected_fold, j));

            if isfile(forecast_file)

                data = load(forecast_file);

                avg_all_months(:, :, jj) = data;

                fold_filename = fullfile(output_folder, ...
                    sprintf('Fold%d_j%d.txt', selected_fold, jj));

                save(fold_filename, 'data', '-ascii');

            else
                warning('File %s not found.', forecast_file);
            end
        end

        if isempty(avg_all_months)
            warning('No forecast files loaded for %s Fold %d. Skipping.', ...
                seg_name, selected_fold);
            continue;
        end

        % =================================================
        % Compute maximum yield and best month
        % =================================================
        [max_matrix, max_index] = max(avg_all_months, [], 3);

        month_of_max = actual_months(max_index);

        nan_padding = NaN(20, size(max_matrix, 2));

        original_file = fullfile(output_folder, ...
            sprintf('Fold%d_j4.txt', selected_fold));

        if ~isfile(original_file)
            warning('Original yielding file %s not found. Skipping %s Fold %d.', ...
                original_file, seg_name, selected_fold);
            continue;
        end

        original_yielding = load(original_file);

        max_matrix_padded = [nan_padding; max_matrix];
        month_of_max_padded = [nan_padding; month_of_max];
        original_yielding_padded = [nan_padding; original_yielding];

        improved_yielding = max_matrix_padded - original_yielding_padded;

        % =================================================
        % Reshape block-wise
        % =================================================
        num_blocks = floor(size(max_matrix_padded, 1) / block_size);
        num_cols = size(max_matrix_padded, 2);

        reshaped_June = zeros(block_size * num_cols, num_blocks);
        reshaped_improved = zeros(block_size * num_cols, num_blocks);
        reshaped_month_of_max = zeros(block_size * num_cols, num_blocks);
        reshaped_max_matrix = zeros(block_size * num_cols, num_blocks);

        for b = 1:num_blocks

            row_start = (b - 1) * block_size + 1;
            row_end = row_start + block_size - 1;

            block_June = original_yielding_padded(row_start:row_end, :);
            block_imp = improved_yielding(row_start:row_end, :);
            block_mon = month_of_max_padded(row_start:row_end, :);
            block_max = max_matrix_padded(row_start:row_end, :);

            reshaped_June(:, b) = reshape(block_June, [], 1);
            reshaped_improved(:, b) = reshape(block_imp, [], 1);
            reshaped_month_of_max(:, b) = reshape(block_mon, [], 1);
            reshaped_max_matrix(:, b) = reshape(block_max, [], 1);

        end

        % =================================================
        % Save intermediate outputs in Seg#/Fold_#
        % =================================================
        writematrix(coordinates, ...
            fullfile(output_folder, 'Coordinates.txt'), ...
            'Delimiter', 'tab');

        writematrix(reshaped_June, ...
            fullfile(output_folder, 'reshaped_June_Yielding.txt'), ...
            'Delimiter', 'tab');

        writematrix(reshaped_improved, ...
            fullfile(output_folder, 'Reshaped_Improved_Yielding.txt'), ...
            'Delimiter', 'tab');

        writematrix(reshaped_month_of_max, ...
            fullfile(output_folder, 'Reshaped_Month_of_Max.txt'), ...
            'Delimiter', 'tab');

        writematrix(reshaped_max_matrix, ...
            fullfile(output_folder, 'Reshaped_MaximumValues.txt'), ...
            'Delimiter', 'tab');

        % =================================================
        % Load saved files from fold folder
        % =================================================
        coordinates_loaded = readmatrix(fullfile(output_folder, ...
            'Coordinates.txt'));

        month_of_max_loaded = readmatrix(fullfile(output_folder, ...
            'Reshaped_Month_of_Max.txt'));

        maximum_values_loaded = readmatrix(fullfile(output_folder, ...
            'Reshaped_MaximumValues.txt'));

        improved_yielding_loaded = readmatrix(fullfile(output_folder, ...
            'Reshaped_Improved_Yielding.txt'));

        June_Yielding_loaded = readmatrix(fullfile(output_folder, ...
            'reshaped_June_Yielding.txt'));

        % =================================================
        % Validate sizes
        % =================================================
        if size(coordinates_loaded, 1) ~= size(month_of_max_loaded, 1)
            error('Mismatch in rows between Coordinates and data files for %s Fold %d.', ...
                seg_name, selected_fold);
        end

        % =================================================
        % Create year-based report
        % =================================================
        month_headers = strcat("Month_", string(years));
        maxval_headers = strcat("MaxVal_", string(years));
        improve_headers = strcat("Improve_", string(years));
        june_headers = strcat("June_", string(years));

        all_headers = ["Latitude", "Longitude", ...
                       month_headers, ...
                       maxval_headers, ...
                       improve_headers, ...
                       june_headers];

        combined_data = [coordinates_loaded, ...
                         month_of_max_loaded, ...
                         maximum_values_loaded, ...
                         improved_yielding_loaded, ...
                         June_Yielding_loaded];

        combined_table = array2table(combined_data, ...
            'VariableNames', all_headers);

        excel_filename = fullfile(output_folder, ...
            sprintf('Report_%s_Fold%d_CMIP_%d_%d_GIS.xlsx', ...
            seg_name, selected_fold, years(1), years(end)));

        writetable(combined_table, excel_filename);

        fprintf('Yearly Excel file saved as %s\n', excel_filename);

        % =================================================
        % Create averaged GIS report for this fold
        % =================================================
        dataTable = readtable(excel_filename);

        coords = dataTable(:, 1:2);

        Month = round(mean(dataTable{:, 3:5}, 2, 'omitnan'));
        Max_Yield = round(mean(dataTable{:, 6:8}, 2, 'omitnan'));
        Imp_Yield = round(mean(dataTable{:, 9:11}, 2, 'omitnan'));
        Jun_Yield = round(mean(dataTable{:, 12:14}, 2, 'omitnan'));

        resultTable = [coords, table(Month, Max_Yield, Imp_Yield, Jun_Yield)];

        % Validate mask size
        if height(maskTable) ~= height(resultTable)
            error('Row mismatch between Mask_Zero.xlsx and %s Fold %d result table.', ...
                seg_name, selected_fold);
        end

        % Apply zero mask
        zero_mask = maskTable.Max_Yield == 0;

        resultTable.Max_Yield(zero_mask) = 0;
        resultTable.Imp_Yield(zero_mask) = 0;
        resultTable.Jun_Yield(zero_mask) = 0;

        avg_excel_filename = fullfile(output_folder, ...
            sprintf('Average_%s_Fold%d_6Month_%d_%d_to_GIS.xlsx', ...
            seg_name, selected_fold, years(1), years(end)));

        writetable(resultTable, avg_excel_filename);

        fprintf('Averaged GIS Excel file saved as %s\n', avg_excel_filename);

    end

    fprintf('\nFinished processing %s.\n', seg_name);

end

fprintf('\nAll segments and folds processed successfully.\n');


%% =========================================================
% Combine all segments into continuous yearly Excel files
% Output files are saved in the folder where this code runs
% =========================================================

all_years = 2017:2100;
metric_names = {'Month', 'MaxVal', 'Improve', 'June'};

output_files = containers.Map;
output_files('Month')   = fullfile(pwd, 'AllSegments_Month.xlsx');
output_files('MaxVal')  = fullfile(pwd, 'AllSegments_MaxVal.xlsx');
output_files('Improve') = fullfile(pwd, 'AllSegments_Improve.xlsx');
output_files('June')    = fullfile(pwd, 'AllSegments_June.xlsx');

% Delete old output files if they already exist
for m = 1:length(metric_names)
    metric = metric_names{m};
    if isfile(output_files(metric))
        delete(output_files(metric));
    end
end

for selected_fold = fold_range

    fprintf('\nCombining all segments for Fold %d...\n', selected_fold);

    coords_master = [];

    combined_Month   = [];
    combined_MaxVal  = [];
    combined_Improve = [];
    combined_June    = [];

    for seg_num = seg_range

        seg_name = sprintf('Seg%d', seg_num);
        seg_folder = fullfile(parent_folder, seg_name);
        fold_folder = fullfile(seg_folder, sprintf('Fold_%d', selected_fold));

        years = 2017 + 3*(seg_num - 1) : 2017 + 3*seg_num - 1;

        report_file = fullfile(fold_folder, ...
            sprintf('Report_%s_Fold%d_CMIP_%d_%d_GIS.xlsx', ...
            seg_name, selected_fold, years(1), years(end)));

        if ~isfile(report_file)
            warning('Report file not found: %s. Skipping.', report_file);
            continue;
        end

        T = readtable(report_file);

        coords_current = T{:, 1:2};

        if isempty(coords_master)
            coords_master = coords_current;
        else
            if size(coords_current,1) ~= size(coords_master,1)
                error('Row mismatch in %s Fold %d.', seg_name, selected_fold);
            end
        end

        for yy = years

            combined_Month = [combined_Month, ...
                T{:, sprintf('Month_%d', yy)}];

            combined_MaxVal = [combined_MaxVal, ...
                T{:, sprintf('MaxVal_%d', yy)}];

            combined_Improve = [combined_Improve, ...
                T{:, sprintf('Improve_%d', yy)}];

            combined_June = [combined_June, ...
                T{:, sprintf('June_%d', yy)}];

        end
    end

    headers = [{'Latitude', 'Longitude'}, cellstr(string(all_years))];

    sheet_name = sprintf('Fold_%d', selected_fold);

    writecell([headers; num2cell([coords_master, combined_Month])], ...
        output_files('Month'), 'Sheet', sheet_name);

    writecell([headers; num2cell([coords_master, combined_MaxVal])], ...
        output_files('MaxVal'), 'Sheet', sheet_name);

    writecell([headers; num2cell([coords_master, combined_Improve])], ...
        output_files('Improve'), 'Sheet', sheet_name);

    writecell([headers; num2cell([coords_master, combined_June])], ...
        output_files('June'), 'Sheet', sheet_name);

end

fprintf('\nAll yearly sequence Excel files saved in:\n%s\n', pwd);


%% =========================================================
% Uncertainty analysis for Fig. 12
% Uses fold-specific yearly outputs
% =========================================================

historical_baseline = 1615;   % historical average yield [kg/ha]
all_years = 2017:2100;
n_years = length(all_years);
n_folds = length(fold_range);

june_file = fullfile(pwd, 'AllSegments_June.xlsx');
maxval_file = fullfile(pwd, 'AllSegments_MaxVal.xlsx');

June_fold_mean = NaN(n_folds, n_years);
MaxVal_fold_mean = NaN(n_folds, n_years);

for f = 1:n_folds

    selected_fold = fold_range(f);
    sheet_name = sprintf('Fold_%d', selected_fold);

    % Read June and MaxVal files
    T_june = readtable(june_file, 'Sheet', sheet_name);
    T_max  = readtable(maxval_file, 'Sheet', sheet_name);

    % Columns 1 and 2 are Latitude and Longitude
    June_data = T_june{:, 3:end};
    MaxVal_data = T_max{:, 3:end};

    % Average over all woredas for each year
    June_fold_mean(f, :) = mean(June_data, 1, 'omitnan');
    MaxVal_fold_mean(f, :) = mean(MaxVal_data, 1, 'omitnan');

end

% =========================================================
% Calculate uncertainty statistics across folds
% =========================================================

June_mean = mean(June_fold_mean, 1, 'omitnan');
June_std  = std(June_fold_mean, 0, 1, 'omitnan');
June_min  = min(June_fold_mean, [], 1, 'omitnan');
June_max  = max(June_fold_mean, [], 1, 'omitnan');

MaxVal_mean = mean(MaxVal_fold_mean, 1, 'omitnan');
MaxVal_std  = std(MaxVal_fold_mean, 0, 1, 'omitnan');
MaxVal_min  = min(MaxVal_fold_mean, [], 1, 'omitnan');
MaxVal_max  = max(MaxVal_fold_mean, [], 1, 'omitnan');

% Relative improvement
Improvement_percent_folds = ...
    ((MaxVal_fold_mean - June_fold_mean) ./ June_fold_mean) * 100;

Improvement_mean = mean(Improvement_percent_folds, 1, 'omitnan');
Improvement_std  = std(Improvement_percent_folds, 0, 1, 'omitnan');
Improvement_min  = min(Improvement_percent_folds, [], 1, 'omitnan');
Improvement_max  = max(Improvement_percent_folds, [], 1, 'omitnan');

% Overall maximum improvement with uncertainty
overall_max_improvement = max(Improvement_mean, [], 'omitnan');
overall_max_upper = max(Improvement_max, [], 'omitnan');
overall_max_lower = max(Improvement_min, [], 'omitnan');

fprintf('\nMaximum mean improvement = %.2f %%\n', overall_max_improvement);
fprintf('Fold-based uncertainty range = %.2f %% to %.2f %%\n', ...
    overall_max_lower, overall_max_upper);

% =========================================================
% Save uncertainty summary to Excel
% =========================================================

summaryTable = table( ...
    all_years', ...
    June_mean', June_std', June_min', June_max', ...
    MaxVal_mean', MaxVal_std', MaxVal_min', MaxVal_max', ...
    Improvement_mean', Improvement_std', Improvement_min', Improvement_max', ...
    'VariableNames', { ...
    'Year', ...
    'June_Mean', 'June_STD', 'June_Min', 'June_Max', ...
    'MaxVal_Mean', 'MaxVal_STD', 'MaxVal_Min', 'MaxVal_Max', ...
    'Improvement_Mean_Percent', 'Improvement_STD_Percent', ...
    'Improvement_Min_Percent', 'Improvement_Max_Percent'});

writetable(summaryTable, fullfile(pwd, 'Fig12_Fold_Uncertainty_Summary.xlsx'));

% =========================================================
% Plot Fig. 12-style uncertainty time series
% =========================================================

figure('Color', 'w', 'Position', [100 100 1200 650]);
hold on

% Shaded uncertainty range for June
fill([all_years, fliplr(all_years)], ...
     [June_min, fliplr(June_max)], ...
     [0.8 0.8 0.8], ...
     'EdgeColor', 'none', ...
     'FaceAlpha', 0.35);

% Shaded uncertainty range for MaxVal
fill([all_years, fliplr(all_years)], ...
     [MaxVal_min, fliplr(MaxVal_max)], ...
     [0.6 0.6 0.6], ...
     'EdgeColor', 'none', ...
     'FaceAlpha', 0.35);

% Fold-specific lines
for f = 1:n_folds
    plot(all_years, June_fold_mean(f, :), '--', 'LineWidth', 0.8);
    plot(all_years, MaxVal_fold_mean(f, :), '-', 'LineWidth', 0.8);
end

% Mean lines
plot(all_years, June_mean, 'k--', 'LineWidth', 2.5);
plot(all_years, MaxVal_mean, 'k-', 'LineWidth', 2.5);

% Historical baseline
yline(historical_baseline, 'r--', ...
    'Historical average = 1615 kg/ha', ...
    'LineWidth', 2);

xlabel('Year');
ylabel('Average maize yield across woredas (kg/ha)');
title('Projected maize yield with fold-based uncertainty');
grid on
box on

legend({'June uncertainty range', ...
        'MaxVal uncertainty range', ...
        'Fold-specific June projections', ...
        'Fold-specific MaxVal projections', ...
        'Mean June', ...
        'Mean MaxVal', ...
        'Historical baseline'}, ...
        'Location', 'best');

saveas(gcf, fullfile(pwd, 'Fig12_Fold_Uncertainty_TimeSeries.png'));
savefig(gcf, fullfile(pwd, 'Fig12_Fold_Uncertainty_TimeSeries.fig'));

fprintf('\nFig. 12 uncertainty plot saved.\n');
fprintf('Summary Excel saved as Fig12_Fold_Uncertainty_Summary.xlsx\n');


%% =========================================================
% Fig. 12 grouped-period uncertainty plot
% Periods: 2017-2040, 2041-2060, 2061-2080, 2081-2100
% =========================================================

period_labels = {'2017-2040', '2041-2060', ...
                 '2061-2080', '2081-2100'};

period_ranges = [2017 2040;
                 2041 2060;
                 2061 2080;
                 2081 2100];

n_periods = size(period_ranges, 1);

June_period_folds = NaN(n_folds, n_periods);
MaxVal_period_folds = NaN(n_folds, n_periods);

% =========================================================
% Compute period averages for each fold
% =========================================================
for p = 1:n_periods

    y1 = period_ranges(p, 1);
    y2 = period_ranges(p, 2);

    idx = all_years >= y1 & all_years <= y2;

    for f = 1:n_folds

        June_period_folds(f, p) = ...
            mean(June_fold_mean(f, idx), 'omitnan');

        MaxVal_period_folds(f, p) = ...
            mean(MaxVal_fold_mean(f, idx), 'omitnan');

    end
end

% =========================================================
% Statistics across folds
% =========================================================
June_period_mean = mean(June_period_folds, 1, 'omitnan');
June_period_min  = min(June_period_folds, [], 1, 'omitnan');
June_period_max  = max(June_period_folds, [], 1, 'omitnan');

MaxVal_period_mean = mean(MaxVal_period_folds, 1, 'omitnan');
MaxVal_period_min  = min(MaxVal_period_folds, [], 1, 'omitnan');
MaxVal_period_max  = max(MaxVal_period_folds, [], 1, 'omitnan');

% =========================================================
% Improvement statistics
% =========================================================
Improvement_period_folds = ...
    ((MaxVal_period_folds - June_period_folds) ...
    ./ June_period_folds) * 100;

Improvement_period_mean = ...
    mean(Improvement_period_folds, 1, 'omitnan');

Improvement_period_min = ...
    min(Improvement_period_folds, [], 1, 'omitnan');

Improvement_period_max = ...
    max(Improvement_period_folds, [], 1, 'omitnan');

% =========================================================
% Save grouped summary table
% =========================================================
groupSummaryTable = table( ...
    string(period_labels)', ...
    June_period_mean', June_period_min', June_period_max', ...
    MaxVal_period_mean', MaxVal_period_min', MaxVal_period_max', ...
    Improvement_period_mean', ...
    Improvement_period_min', ...
    Improvement_period_max', ...
    'VariableNames', { ...
    'Period', ...
    'June_Mean', 'June_Min', 'June_Max', ...
    'MaxVal_Mean', 'MaxVal_Min', 'MaxVal_Max', ...
    'Improvement_Mean_Percent', ...
    'Improvement_Min_Percent', ...
    'Improvement_Max_Percent'});

writetable(groupSummaryTable, ...
    fullfile(pwd, ...
    'Fig12_Grouped_Period_Uncertainty_Summary.xlsx'));

% =========================================================
% Plot grouped-period uncertainty figure
% =========================================================

x = 1:n_periods;

figure('Color', 'w', ...
       'Position', [100 100 1300 700]);

hold on

% =========================================================
% Plot fold-specific lines with individual legends
% =========================================================
for f = 1:n_folds

    selected_fold = fold_range(f);

    plot(x - 0.08, ...
         June_period_folds(f, :), ...
         '--', ...
         'LineWidth', 1.2, ...
         'DisplayName', ...
         sprintf('Fold %d June', selected_fold));

    plot(x + 0.08, ...
         MaxVal_period_folds(f, :), ...
         '-', ...
         'LineWidth', 1.2, ...
         'DisplayName', ...
         sprintf('Fold %d MaxVal', selected_fold));

end

% =========================================================
% Plot mean values with uncertainty ranges
% =========================================================
errorbar(x - 0.08, ...
    June_period_mean, ...
    June_period_mean - June_period_min, ...
    June_period_max - June_period_mean, ...
    'k--o', ...
    'LineWidth', 2.5, ...
    'MarkerSize', 9, ...
    'CapSize', 12, ...
    'DisplayName', ...
    'Mean June with fold range');

errorbar(x + 0.08, ...
    MaxVal_period_mean, ...
    MaxVal_period_mean - MaxVal_period_min, ...
    MaxVal_period_max - MaxVal_period_mean, ...
    'k-o', ...
    'LineWidth', 2.5, ...
    'MarkerSize', 9, ...
    'CapSize', 12, ...
    'DisplayName', ...
    'Mean MaxVal with fold range');

% =========================================================
% Historical baseline
% =========================================================
yline(historical_baseline, ...
    'r--', ...
    'Historical average = 1615 kg/ha', ...
    'LineWidth', 2.5, ...
    'DisplayName', ...
    'Historical baseline');

% =========================================================
% Axis formatting
% =========================================================
xticks(x);
xticklabels(period_labels);

xlabel('Projection period', ...
    'FontSize', 15);

ylabel('Average maize yield across woredas (kg/ha)', ...
    'FontSize', 15);

title('Projected maize yield by future period with fold-based uncertainty', ...
    'FontSize', 17, ...
    'FontWeight', 'bold');

set(gca, ...
    'FontSize', 13, ...
    'LineWidth', 1.2);

grid on
box on

% =========================================================
% Show legend
% =========================================================
legend('show', ...
       'Location', 'eastoutside', ...
       'FontSize', 11);

% =========================================================
% Save figure
% =========================================================
saveas(gcf, ...
    fullfile(pwd, ...
    'Fig12_Grouped_Period_Uncertainty.png'));

savefig(gcf, ...
    fullfile(pwd, ...
    'Fig12_Grouped_Period_Uncertainty.fig'));

fprintf('\nGrouped-period Fig. 12 uncertainty plot saved.\n');

fprintf('Grouped summary Excel saved as:\n');

fprintf('Fig12_Grouped_Period_Uncertainty_Summary.xlsx\n');


%% =========================================================
% Publication-quality flexible multi-year uncertainty plot
% Shows fold-based 95% confidence intervals + positive crop-loss risk
% Adds ensemble mean improvement and minimum improvement across all folds
% Min labels are placed beside the lowest MaxVal fold line
% =========================================================

avg_window_years = 5;   % <<< choose averaging window

start_year = all_years(1);
end_year   = all_years(end);

custom_starts = start_year:avg_window_years:end_year;
custom_ends   = min(custom_starts + avg_window_years - 1, end_year);

n_custom_periods = length(custom_starts);

custom_labels = strings(1, n_custom_periods);

for p = 1:n_custom_periods
    custom_labels(p) = sprintf('%d-%d', custom_starts(p), custom_ends(p));
end

June_custom_folds   = NaN(n_folds, n_custom_periods);
MaxVal_custom_folds = NaN(n_folds, n_custom_periods);

%% Compute custom period averages for each fold
for p = 1:n_custom_periods

    idx = all_years >= custom_starts(p) & ...
          all_years <= custom_ends(p);

    for f = 1:n_folds
        June_custom_folds(f, p) = mean(June_fold_mean(f, idx), 'omitnan');
        MaxVal_custom_folds(f, p) = mean(MaxVal_fold_mean(f, idx), 'omitnan');
    end
end

%% Mean and 95% confidence intervals
June_mean = mean(June_custom_folds, 1, 'omitnan');
June_std  = std(June_custom_folds, 0, 1, 'omitnan');
June_ci   = 1.96 * June_std ./ sqrt(n_folds);

MaxVal_mean = mean(MaxVal_custom_folds, 1, 'omitnan');
MaxVal_std  = std(MaxVal_custom_folds, 0, 1, 'omitnan');
MaxVal_ci   = 1.96 * MaxVal_std ./ sqrt(n_folds);

%% Ensemble mean improvement percentage
Improvement_percent = ...
    ((MaxVal_mean - June_mean) ./ June_mean) * 100;

%% Minimum improvement across ALL folds
Fold_Improvement_All = ...
    ((MaxVal_custom_folds - June_custom_folds) ./ ...
      June_custom_folds) * 100;

Min_Improvement = min(Fold_Improvement_All, [], 1, 'omitnan');

[~, Min_Improvement_Fold] = ...
    min(Fold_Improvement_All, [], 1, 'omitnan');

%% Crop-loss percentage relative to historical baseline
% Only positive crop losses are shown
CropLoss_percent = ...
    ((historical_baseline - June_mean) ./ historical_baseline) * 100;

CropLoss_percent(CropLoss_percent < 0) = 0;

%% Save summary table
customSummaryTable = table( ...
    custom_labels', ...
    June_mean', ...
    June_ci', ...
    MaxVal_mean', ...
    MaxVal_ci', ...
    Improvement_percent', ...
    Min_Improvement', ...
    Min_Improvement_Fold', ...
    CropLoss_percent', ...
    'VariableNames', { ...
    'Period', ...
    'June_Mean', ...
    'June_95CI', ...
    'MaxVal_Mean', ...
    'MaxVal_95CI', ...
    'Mean_Improvement_Percent', ...
    'Minimum_Fold_Improvement_Percent', ...
    'Minimum_Improvement_Fold', ...
    'CropLoss_Percent'});

summary_filename = fullfile(pwd, ...
    sprintf('Fig12_%dYear_Publication_CI_CropLoss_Summary.xlsx', ...
    avg_window_years));

writetable(customSummaryTable, summary_filename);

%% =========================================================
% Plot
% =========================================================
x = 1:n_custom_periods;

figure('Color','w', 'Position',[100 100 1700 850]);
hold on

%% Right axis: positive crop-loss risk bars
yyaxis right

bar(x, CropLoss_percent, ...
    0.55, ...
    'FaceAlpha', 0.20, ...
    'EdgeColor', 'none', ...
    'DisplayName', 'Crop-loss risk');

ylabel('Crop-loss risk relative to historical baseline (%)', ...
       'FontSize', 16);

if max(CropLoss_percent) > 0
    ylim([0 max(CropLoss_percent) * 1.35]);
else
    ylim([0 1]);
end

ax = gca;
ax.YAxis(2).Color = [0.35 0.35 0.35];

%% Left axis: yield curves
yyaxis left

fold_colors = lines(n_folds);

for f = 1:n_folds

    current_color = fold_colors(f,:);
    display_fold = f;

    plot(x, June_custom_folds(f,:), ...
         '--', ...
         'Color', current_color, ...
         'LineWidth', 1.2, ...
         'DisplayName', sprintf('Fold %d June', display_fold));

    plot(x, MaxVal_custom_folds(f,:), ...
         '-', ...
         'Color', current_color, ...
         'LineWidth', 1.5, ...
         'DisplayName', sprintf('Fold %d MaxVal', display_fold));
end

%% 95% confidence interval shaded bands
fill([x fliplr(x)], ...
     [June_mean - June_ci fliplr(June_mean + June_ci)], ...
     [0.85 0.85 0.85], ...
     'EdgeColor','none', ...
     'FaceAlpha',0.40, ...
     'DisplayName','June 95% CI');

fill([x fliplr(x)], ...
     [MaxVal_mean - MaxVal_ci fliplr(MaxVal_mean + MaxVal_ci)], ...
     [0.65 0.65 0.65], ...
     'EdgeColor','none', ...
     'FaceAlpha',0.30, ...
     'DisplayName','MaxVal 95% CI');

%% Mean lines
plot(x, June_mean, ...
     'k--o', ...
     'LineWidth', 3.0, ...
     'MarkerSize', 8, ...
     'MarkerFaceColor','w', ...
     'DisplayName','June onset mean');

plot(x, MaxVal_mean, ...
     'k-o', ...
     'LineWidth', 3.0, ...
     'MarkerSize', 8, ...
     'MarkerFaceColor','k', ...
     'DisplayName','Yield-maximizing onset mean');

%% Historical baseline
yline(historical_baseline, ...
      'r--', ...
      'LineWidth', 2.5, ...
      'DisplayName','Historical baseline');

text( ...
    n_custom_periods + 1.0, ...
    historical_baseline + 50, ...
    sprintf('Historical baseline = %.0f kg ha^{-1}', historical_baseline), ...
    'Color', 'r', ...
    'FontSize', 11, ...
    'FontWeight', 'bold', ...
    'HorizontalAlignment', 'right');

%% Add improvement labels
for p = 1:n_custom_periods

    %% Ensemble mean improvement label
    text(x(p), ...
         MaxVal_mean(p) + MaxVal_ci(p) + 45, ...
         sprintf('+%.1f%%', Improvement_percent(p)), ...
         'HorizontalAlignment','center', ...
         'FontSize',10, ...
         'FontWeight','bold', ...
         'Color','k');

    %% Conservative minimum improvement label
    % Value = minimum improvement among all folds
    % Position = beside the lowest MaxVal fold line
    [~, lowest_MaxVal_fold] = min(MaxVal_custom_folds(:,p), [], 'omitnan');

    text(x(p) - 0.10, ...
         MaxVal_custom_folds(lowest_MaxVal_fold,p) - 35, ...
         sprintf('min %.1f%%', Min_Improvement(p)), ...
         'HorizontalAlignment','right', ...
         'FontSize',8, ...
         'FontWeight','bold', ...
         'Color',[0.00 0.45 0.00]);

end

%% Add crop-loss labels on bars
yyaxis right

for p = 1:n_custom_periods

    if CropLoss_percent(p) > 0
        text(x(p), ...
             CropLoss_percent(p) + 1.0, ...
             sprintf('%.1f%%', CropLoss_percent(p)), ...
             'HorizontalAlignment','center', ...
             'FontSize',9, ...
             'Color',[0.35 0.35 0.35]);
    end

end

yyaxis left

%% Axis formatting
xticks(x);
xticklabels(custom_labels);
xtickangle(45);

xlabel('Projection period', 'FontSize',16);

ylabel('Average maize yield across woredas (kg ha^{-1})', ...
       'FontSize',16);

title(sprintf(['Projected maize yield averaged every %d years ', ...
               'with fold-based 95%% confidence intervals'], ...
               avg_window_years), ...
      'FontSize',18, ...
      'FontWeight','bold');

set(gca, ...
    'FontSize',13, ...
    'LineWidth',1.2);

ax = gca;
ax.YAxis(1).Color = 'k';

grid on
box on

legend( ...
    'Location','northeast', ...
    'NumColumns',2, ...
    'FontSize',8, ...
    'Box','on');

%% Save figure
saveas(gcf, fullfile(pwd, ...
    sprintf('Fig12_%dYear_Publication_CI_CropLoss.png', ...
    avg_window_years)));

savefig(gcf, fullfile(pwd, ...
    sprintf('Fig12_%dYear_Publication_CI_CropLoss.fig', ...
    avg_window_years)));

fprintf('\nPublication-quality %d-year CI + crop-loss plot saved.\n', ...
    avg_window_years);

fprintf('Summary table saved:\n%s\n', ...
    summary_filename);