clc;
clear;

% Get list of all Excel files in the current folder
fileList = dir('*.xlsx');  % Change to '*.xls' if needed

% Check if files are found
if isempty(fileList)
    error('No Excel files found in the current directory.');
end

% Initialize variables
numFiles = length(fileList);
dataSum = [];
headers = {};
col1 = [];
col2 = [];

% Loop over each Excel file
for k = 1:numFiles
    filename = fileList(k).name;
    fprintf('Reading file: %s\n', filename);
    
    % Read the data
    [numericData, txtHeaders, raw] = xlsread(filename);

    % On first file, initialize sum and store first two columns and headers
    if k == 1
        dataSum = numericData(:, 3:end);
        col1 = raw(2:end, 1);  % Assuming 1st column is non-numeric (e.g., ID)
        col2 = raw(2:end, 2);  % 2nd column (e.g., date)
        headers = raw(1, :);   % Get header row
    else
        % Add numeric part (skip first two columns)
        dataSum = dataSum + numericData(:, 3:end);
    end
end

% Average and round the data
dataAvg = dataSum / numFiles;

% === Masking step: if column 4 is zero, set column 3 to zero ===
col3 = dataAvg(:, 1);    % column 3 (first numeric column after col1,col2)
col4 = dataAvg(:, 2);    % column 4 (second numeric column after col1,col2)

col3(col4 == 0) = 0;     % apply mask
dataAvg(:, 1) = col3;    % replace in data matrix

% Combine columns back
finalData = [col1, col2, num2cell(dataAvg)];

% Write to Excel file
outputFile = 'Averaged_6Month_12SEG_2061_2080.xlsx';
xlswrite(outputFile, [headers; finalData]);

fprintf('Averaged and masked data written to %s\n', outputFile);
