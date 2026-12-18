clc;
clear all;
close all;

% Output Excel file name
excel_filename = 'All_Accuracy_Metrics.xlsx';

% Prepare to collect all fold metric matrices
all_fold_matrices = [];
metric_names_all = {};

% Loop through all 6 text files
for file_idx = 0:5
    % Define filename
    filename = sprintf('output_%d.txt', file_idx);

    % Read lines from file
    fid = fopen(filename, 'r');
    lines = textscan(fid, '%s', 'Delimiter', '\n');
    fclose(fid);
    lines = lines{1};

    % Initialize variables
    stations = [];
    metric_names = {};
    metrics_per_station = {};
    current_metrics = containers.Map;

    % Helper to parse a metric line
    parse_line = @(line) deal(strtrim(extractBefore(line, ':')), str2double(strtrim(extractAfter(line, ':'))));

    % Process lines
    for i = 1:length(lines)
        line = strtrim(lines{i});
        if startsWith(line, 'Station:')
            if ~isempty(current_metrics)
                metrics_per_station{end+1} = current_metrics;
            end
            station_num = str2double(extractAfter(line, 'Station:'));
            stations(end+1) = station_num;
            current_metrics = containers.Map;
        elseif contains(line, ':')
            [key, value] = parse_line(line);
            current_metrics(key) = value;
            if ~ismember(key, metric_names)
                metric_names{end+1} = key;
            end
        end
    end
    % Append last station's metrics
    metrics_per_station{end+1} = current_metrics;

    % Build numeric matrix
    num_metrics = numel(metric_names);
    num_stations = numel(stations);
    metric_matrix = NaN(num_metrics, num_stations);

    for s = 1:num_stations
        metric_map = metrics_per_station{s};
        for m = 1:num_metrics
            key = metric_names{m};
            if isKey(metric_map, key)
                metric_matrix(m, s) = metric_map(key);
            end
        end
    end

    % Add average as a new column
    avg_column = mean(metric_matrix, 2, 'omitnan');
    metric_matrix_with_avg = [metric_matrix, avg_column];

    % Store for averaging later
    all_fold_matrices(:, :, file_idx + 1) = metric_matrix;  % 3D array
    metric_names_all = metric_names;

    % Column names
    column_names = [compose("Station_%d", stations), "Average"];

    % Create table
    T = array2table(metric_matrix_with_avg, 'RowNames', metric_names, ...
        'VariableNames', column_names);

    % Write to Excel sheet
    sheet_name = sprintf('Fold_%d', file_idx);
    writetable(T, excel_filename, 'Sheet', sheet_name, 'WriteRowNames', true);
end

%% Compute Average Across All Folds
mean_over_folds = mean(all_fold_matrices, 3, 'omitnan');  % average across folds

% Add average column across stations
avg_column_overall = mean(mean_over_folds, 2, 'omitnan');
matrix_with_avg = [mean_over_folds, avg_column_overall];

% Final table
column_names_final = [compose("Station_%d", stations), "Average"];
T_all_avg = array2table(matrix_with_avg, 'RowNames', metric_names_all, ...
    'VariableNames', column_names_final);

% Write final average table to separate sheet
writetable(T_all_avg, excel_filename, 'Sheet', 'Average_All_Folds', 'WriteRowNames', true);
