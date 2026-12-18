clc
clear all
close all

% Read the Excel file into a table
filename = 'Report_to_GIS.xlsx';
dataTable = readtable(filename);

% Extract the first two columns
coords = dataTable(:, 1:2);  % Latitude and Longitude

% Compute averages with NaN ignored
Month = round(nanmean(dataTable{:, 3:8}, 2));
Max_Yield = round(nanmean(dataTable{:, 10:14}, 2));
Improvement_raw = round(nanmean(dataTable{:, 15:20}, 2));

% Replace negative values in Improvement with 0
Improvement = max(Improvement_raw, 0);

% Combine all into one table
resultTable = [coords, table(Month, Max_Yield, Improvement)];

% (Optional) Write the result to a new Excel file
writetable(resultTable, 'Average2008_13_to_GIS.xlsx');
