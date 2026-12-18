clc
clear all
close all


% Initialize parameters
i_range = 0:5;
j_range = 1:12;

% Initialize a cell array to store averages
avg_all_months = [];

for j_idx = 1:length(j_range)
    j = j_range(j_idx);  % Actual file index (49 to 60)
    data_sum = 0;
    count = 0;

    for i = i_range
        filename = sprintf('Forecast_%d_%d.txt', i, j);
        
        if isfile(filename)
            data = load(filename);
            if count == 0
                data_sum = zeros(size(data));
            end
            data_sum = data_sum + data;
            count = count + 1;
        else
            warning('File %s not found.', filename);
        end
    end
    
    if count > 0
        avg_data = data_sum / count;
        avg_all_months(:, :, j_idx) = avg_data;  % Store by month index (1 to 12)
        
        % Save using month index, not file index
        avg_filename = sprintf('Average_j%d.txt', j_idx);
        save(avg_filename, 'avg_data', '-ascii');
    else
        warning('No files found for j = %d', j);
    end
end

% Compute the element-wise maximum and the month index with max value
[max_matrix, month_of_max] = max(avg_all_months, [], 3);

% Create NaN padding (19 rows)
nan_padding = NaN(20, size(max_matrix, 2));

% Read the Original Yielding from text file (should already include 19 NaN rows at the top)
original_yielding = load('Average_j6.txt');

% Add the padding
max_matrix_padded = [nan_padding; max_matrix];
month_of_max_padded = [nan_padding; month_of_max];
original_yielding_padded = [nan_padding; original_yielding];


% Compute the improvement
improved_yielding = max_matrix_padded - original_yielding_padded;

% --- PARAMETERS ---
block_size = 115;
num_blocks = floor(size(max_matrix_padded, 1) / block_size);
num_cols = size(max_matrix_padded, 2);

% Initialize containers
reshaped_June = zeros(block_size * num_cols, num_blocks);
reshaped_improved = zeros(block_size * num_cols, num_blocks);
reshaped_month_of_max = zeros(block_size * num_cols, num_blocks);
reshaped_max_matrix = zeros(block_size * num_cols, num_blocks);

% Process block-wise
for b = 1:num_blocks
    row_start = (b - 1) * block_size + 1;
    row_end = row_start + block_size - 1;

    % Extract blocks
    block_June = original_yielding_padded(row_start:row_end, :);
    block_imp = improved_yielding(row_start:row_end, :);
    block_mon = month_of_max_padded(row_start:row_end, :);
    block_max = max_matrix_padded(row_start:row_end, :);

    % Reshape: convert to single column per block
    reshaped_June(:, b) = reshape(block_June, [], 1);
    reshaped_improved(:, b) = reshape(block_imp, [], 1);
    reshaped_month_of_max(:, b) = reshape(block_mon, [], 1);
    reshaped_max_matrix(:, b) = reshape(block_max, [], 1);
end

% --- Read and vertically concatenate all regional Excel files ---
region_names = {'NE', 'NM', 'NW', 'SE', 'SM', 'SW'};
all_region_data = [];  % Initialize combined matrix

for k = 1:length(region_names)
    region = region_names{k};
    filename = sprintf('%s_Ethiopia.xls', region);
    
    if isfile(filename)
        region_matrix = readmatrix(filename);
        all_region_data = [all_region_data; region_matrix];  % Append rows
        fprintf('Loaded and appended file: %s\n', filename);
    else
        warning('File %s not found. Skipping.', filename);
    end
end

% --- Extract Latitude and Longitude columns ---
% Assuming Latitude = column 14, Longitude = column 15
lat_col = 14;
lon_col = 15;

% Check that the matrix has enough columns
if size(all_region_data, 2) >= max(lat_col, lon_col)
    coordinates = all_region_data(:, [lat_col, lon_col]);
    writematrix(coordinates, 'Coordinates.txt', 'Delimiter', 'tab');
    fprintf('Coordinates (Lat, Long) saved to Coordinates.txt\n');
else
    error('Not enough columns in the data to extract Latitude and Longitude.');
end

% Save reshaped results
writematrix(reshaped_June, 'reshaped_June_Yielding.txt', 'Delimiter', 'tab');
writematrix(reshaped_improved, 'Reshaped_Improved_Yielding.txt', 'Delimiter', 'tab');
writematrix(reshaped_month_of_max, 'Reshaped_Month_of_Max.txt', 'Delimiter', 'tab');
writematrix(reshaped_max_matrix, 'Reshaped_MaximumValues.txt', 'Delimiter', 'tab');


% --- Load all files ---
coordinates = readmatrix('Coordinates.txt');
month_of_max = readmatrix('Reshaped_Month_of_Max.txt');
maximum_values = readmatrix('Reshaped_MaximumValues.txt');
improved_yielding = readmatrix('Reshaped_Improved_Yielding.txt');
June_Yielding = readmatrix('reshaped_June_Yielding.txt');

% --- Validate sizes ---
if size(coordinates, 1) ~= size(month_of_max, 1)
    error('Mismatch in number of rows between Coordinates and data files.');
end

% --- Create headers ---
years = 2004:2009;
n_years = length(years);

month_headers = strcat("Month_", string(years));
maxval_headers = strcat("MaxVal_", string(years));
improve_headers = strcat("Improve_", string(years));
june_headers = strcat("June_", string(years));

all_headers = ["Latitude", "Longitude", month_headers, maxval_headers, improve_headers, june_headers];

% --- Combine all data horizontally ---
combined_data = [coordinates, month_of_max, maximum_values, improved_yielding, June_Yielding];

% --- Create table and assign headers ---
combined_table = array2table(combined_data, 'VariableNames', all_headers);

% --- Save to Excel ---
writetable(combined_table, 'Report_ERA5_1979_2014_GIS.xlsx');

fprintf('Combined Excel file saved as Combined_Yielding_Data for GIS.xlsx\n');

