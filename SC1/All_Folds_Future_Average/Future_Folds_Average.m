clc
clear all
close all

% Initialize parameters
i_range = 0:5;
j_range = 1:12;

% Initialize a cell array to store averages
avg_all_months = [];

for j = j_range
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
        avg_all_months(:, :, j) = avg_data;  % Store in 3D array
        % Optionally save
        avg_filename = sprintf('Average_j%d.txt', j);
        save(avg_filename, 'avg_data', '-ascii');
    else
        warning('No files found for j = %d', j);
    end
end

% Compute the element-wise maximum and the month index with max value
[max_matrix, month_of_max] = max(avg_all_months, [], 3);

% Create NaN padding (20 rows)
nan_padding = NaN(20, size(max_matrix, 2));

% Add the padding
max_matrix_padded    = [nan_padding; max_matrix];
month_of_max_padded  = [nan_padding; month_of_max];

% Read the Original Yielding from Excel (should already include 20 NaN rows at the top)
original_yielding = readmatrix('Original Yielding.xlsx');

% Compute the improvement
improved_yielding = max_matrix_padded - original_yielding;

% Set max and improvement to zero where original yielding is zero
zero_mask = (original_yielding == 0);
max_matrix_padded(zero_mask)   = 0;
improved_yielding(zero_mask)   = 0;

% Convert to integers
max_matrix_padded    = round(max_matrix_padded);
month_of_max_padded  = round(month_of_max_padded);
improved_yielding    = round(improved_yielding);

% Set any remaining negative values in improvement to zero
improved_yielding(improved_yielding < 0) = 0;
max_matrix_padded(max_matrix_padded < 0) = 0;

% --- PARAMETERS ---
block_size  = 115;
num_blocks  = floor(size(improved_yielding, 1) / block_size);
num_cols    = size(improved_yielding, 2);

% Initialize containers
reshaped_improved      = zeros(block_size * num_cols, num_blocks);
reshaped_month_of_max  = zeros(block_size * num_cols, num_blocks);
reshaped_max_matrix    = zeros(block_size * num_cols, num_blocks);

% >>> NEW: container for Original Yielding (reshaped)
reshaped_original      = zeros(block_size * num_cols, num_blocks);

% Process block-wise
for b = 1:num_blocks
    row_start = (b - 1) * block_size + 1;
    row_end   = row_start + block_size - 1;

    % Extract blocks
    block_imp  = improved_yielding(row_start:row_end, :);
    block_mon  = month_of_max_padded(row_start:row_end, :);
    block_max  = max_matrix_padded(row_start:row_end, :);

    % >>> NEW: original block
    block_org  = original_yielding(row_start:row_end, :);

    % Reshape: convert to single column per block
    reshaped_improved(:, b)      = reshape(block_imp, [], 1);
    reshaped_month_of_max(:, b)  = reshape(block_mon, [], 1);
    reshaped_max_matrix(:, b)    = reshape(block_max, [], 1);

    % >>> NEW: reshape original
    reshaped_original(:, b)      = reshape(block_org, [], 1);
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
writematrix(reshaped_improved,     'Reshaped_Improved_Yielding.txt', 'Delimiter', 'tab');
writematrix(reshaped_month_of_max, 'Reshaped_Month_of_Max.txt',      'Delimiter', 'tab');
writematrix(reshaped_max_matrix,   'Reshaped_MaximumValues.txt',     'Delimiter', 'tab');

% >>> NEW: save reshaped original (optional)
writematrix(reshaped_original,     'Reshaped_Original_Yielding.txt', 'Delimiter', 'tab');

% --- Load all files ---
coordinates     = readmatrix('Coordinates.txt');
month_of_max    = readmatrix('Reshaped_Month_of_Max.txt');
maximum_values  = readmatrix('Reshaped_MaximumValues.txt');
improved_yielding = readmatrix('Reshaped_Improved_Yielding.txt');

% >>> NEW: load reshaped original
original_values = readmatrix('Reshaped_Original_Yielding.txt');

% --- Validate sizes ---
if size(coordinates, 1) ~= size(month_of_max, 1)
    error('Mismatch in number of rows between Coordinates and data files.');
end

% --- Create headers ---
years      = 2008:2013;
n_years    = length(years);

month_headers    = strcat("Month_",    string(years));
maxval_headers   = strcat("MaxVal_",   string(years));
original_headers = strcat("Original_", string(years));   % <<< NEW
improve_headers  = strcat("Improve_",  string(years));

% Order: Lat, Lon, Month, MaxVal, Original, Improve
all_headers = ["Latitude", "Longitude", month_headers, maxval_headers, original_headers, improve_headers];

% --- Combine all data horizontally ---
combined_data = [coordinates, month_of_max, maximum_values, original_values, improved_yielding];

% --- Create table and assign headers ---
combined_table = array2table(combined_data, 'VariableNames', all_headers);

% --- Save to Excel ---
writetable(combined_table, 'Report_to_GIS.xlsx');

fprintf('Combined Excel file saved as Report_to_GIS.xlsx\n');
