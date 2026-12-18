clc; clear;

nPad   = 19;     % number of zero rows to prepend
nFiles = 6;      % a_pred_0 ... a_pred_5

FinalMatrix = [];   % initialize empty

for i = 0:nFiles-1
    % --- Load file ---
    fname = sprintf('a_pred_%d.txt', i);
    A     = readmatrix(fname);

    % --- Pad with zeros on top ---
    pad   = zeros(nPad, size(A,2));
    A_pad = [pad; A];          % prepend zero rows

    % --- Append to the growing matrix ---
    FinalMatrix = [FinalMatrix; A_pad];
end

% Now FinalMatrix contains all 6 padded matrices stacked vertically
disp(size(FinalMatrix))

% --- PARAMETERS ---
block_size = 115;
num_blocks = floor(size(FinalMatrix, 1) / block_size);
num_cols   = size(FinalMatrix, 2);

% Initialize containers
reshaped_June = zeros(block_size * num_cols, num_blocks);

% Process block-wise
for b = 1:num_blocks
    row_start = (b - 1) * block_size + 1;
    row_end   = row_start + block_size - 1;

    % Extract blocks
    block_June = FinalMatrix(row_start:row_end, :);

    % Reshape: convert to single column per block
    reshaped_June(:, b) = reshape(block_June, [], 1);
end

% --- Read and vertically concatenate all regional Excel files ---
region_names = {'NE', 'NM', 'NW', 'SE', 'SM', 'SW'};
all_region_data = [];

for k = 1:length(region_names)
    region = region_names{k};
    filename = sprintf('%s_Ethiopia.xls', region);
    
    if isfile(filename)
        region_matrix = readmatrix(filename);
        all_region_data = [all_region_data; region_matrix];
        fprintf('Loaded and appended file: %s\n', filename);
    else
        warning('File %s not found. Skipping.', filename);
    end
end

% --- Extract Latitude and Longitude columns ---
lat_col = 14;
lon_col = 15;

if size(all_region_data, 2) >= max(lat_col, lon_col)
    coordinates = all_region_data(:, [lat_col, lon_col]);
else
    error('Not enough columns in the data to extract Latitude and Longitude.');
end

% --- Create headers ---
years   = 2008:2013;                      % adjust if needed
n_years = numel(years);

june_headers = strcat("June_", string(years));
all_headers  = ["Latitude", "Longitude", june_headers];

% --- Compute average across all June year columns (row-wise) ---
avg_col  = mean(reshaped_June, 2, 'omitnan');  % average of all years per row
avg_name = sprintf('June_Avg_%d_%d', years(1), years(end));

% --- Combine all data horizontally (coords, per-year, and the average) ---
combined_data  = [coordinates, reshaped_June, avg_col];
all_headers_ex = [all_headers, string(avg_name)];

% --- Create table and assign headers ---
combined_table = array2table(combined_data, 'VariableNames', all_headers_ex);

%% === Apply masking from Mask_Zero.xlsx ===
maskFile = 'Mask_Zero.xlsx';
if isfile(maskFile)
    maskTable = readtable(maskFile);

    if height(maskTable) ~= height(combined_table)
        error('Row mismatch: mask (%d) vs resultTable (%d).', ...
              height(maskTable), height(combined_table));
    end

    if ~ismember('Max_Yield', maskTable.Properties.VariableNames)
        error('Mask_Zero.xlsx must contain a column named "Max_Yield".');
    end

    zero_mask = maskTable.Max_Yield == 0;

    % Set all yield columns (June years + average) to zero
    combined_table{zero_mask, 3:end} = 0;

    fprintf('Mask applied: %d rows set to zero where Max_Yield == 0.\n', nnz(zero_mask));
else
    warning('Mask file "%s" not found. Skipping masking step.', maskFile);
end

% --- Save to Excel with your requested final name ---
final_xlsx = 'Report_MODFLOW_Train_2008_2013_GIS.xlsx';
writetable(combined_table, final_xlsx);

fprintf('Combined Excel file saved as %s\n', final_xlsx);
