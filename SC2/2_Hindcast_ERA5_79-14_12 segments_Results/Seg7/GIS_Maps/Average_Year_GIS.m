clc
clear all
close all

% Read the Excel file into a table
filename = 'Report_6Month_ERA5_1997_1999_GIS.xlsx';
dataTable = readtable(filename);

% Extract the first two columns
coords = dataTable(:, 1:2);  % Latitude and Longitude

% Compute averages with NaN ignored
Month = round(nanmean(dataTable{:, 3:5}, 2));
Max_Yield = round(nanmean(dataTable{:, 6:8}, 2));
Imp_Yield = round(nanmean(dataTable{:, 9:11}, 2));
Jun_Yield = round(nanmean(dataTable{:, 12:14}, 2));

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
writetable(resultTable, 'Average_6Month_1997_19996_to_GIS.xlsx');
