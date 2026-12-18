clc;
clear all;
close all;

% Base file with columns to append
baseFile = 'Yielding_First_Half.xlsx';

% Check file exists
if ~isfile(baseFile)
    error('File "First_Half.xlsx" not found.');
end

% Read the base data
baseData = xlsread(baseFile);
[numRows_base, ~] = size(baseData);

% List all Excel files in the current folder
fileList = dir('*.xlsx');

for i = 1:length(fileList)
    fileName = fileList(i).name;

    % Skip the base file itself
    if strcmp(fileName, baseFile)
        continue;
    end

    % Read current file
    currentData = xlsread(fileName);
    [numRows_current, ~] = size(currentData);

    % Check that number of rows match
    if numRows_current ~= numRows_base
        warning('Skipping %s: row count (%d) does not match First_Half (%d).', ...
                 fileName, numRows_current, numRows_base);
        continue;
    end

    % Append base data to the right
    updatedData = [currentData, baseData];

    % Overwrite original file
    writematrix(updatedData, fileName);

    fprintf('Appended First_Half to: %s\n', fileName);
end