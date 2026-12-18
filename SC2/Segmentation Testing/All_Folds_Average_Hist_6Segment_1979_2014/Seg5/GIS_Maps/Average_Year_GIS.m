clc
clear all
close all

% Read the Excel file into a table
filename = 'Report_ERA5_2004_2009_GIS.xlsx';
dataTable = readtable(filename);

% Extract the first two columns
coords = dataTable(:, 1:2);  % Latitude and Longitude

% Compute averages with NaN ignored
Month = round(nanmean(dataTable{:, 3:8}, 2));
Max_Yield = round(nanmean(dataTable{:, 9:14}, 2));
Imp_Yield = round(nanmean(dataTable{:, 15:20}, 2));
Jun_Yield = round(nanmean(dataTable{:, 21:26}, 2));

% Combine all into one table
resultTable = [coords, table(Month, Max_Yield, Imp_Yield, Jun_Yield)];

% --- Read mask and apply condition ---
maskTable = readtable('Mask_Zero.xlsx');

if height(maskTable) ~= height(resultTable)
    error('Row mismatch between mask and result table.');
end

% Find rows where Max_Yield in mask is zero
zero_mask = maskTable.Max_Yield == 0;

% Apply mask: set selected yield columns to zero
resultTable.Max_Yield(zero_mask) = 0;
resultTable.Imp_Yield(zero_mask) = 0;
resultTable.Jun_Yield(zero_mask) = 0;

% (Optional) Write the result to a new Excel file
writetable(resultTable, 'Average_2004_2009_to_GIS.xlsx');
