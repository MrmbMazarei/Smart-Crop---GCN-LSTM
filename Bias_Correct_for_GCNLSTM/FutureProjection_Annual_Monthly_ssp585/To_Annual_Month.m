clc;
clear;

% List all Excel files in the folder
%%%%%%%Be careful that when you are runing model again it will read all the
%%%%%%%results as the input, SO DELET RESULTS BEFORE RUNING AGAIN!!!!
fileList = dir('*.xlsx');


    FinalResult1 = zeros(115*1032/12,0);
    FinalResult2 = zeros(115*1032/12,0);
    FinalResult3 = zeros(115*1032/12,0);
    FinalResult4 = zeros(115*1032/12,0);
    FinalResult5 = zeros(115*1032/12,0);
    FinalResult6 = zeros(115*1032/12,0);
    FinalResult7 = zeros(115*1032/12,0);
    FinalResult8 = zeros(115*1032/12,0);
    FinalResult9 = zeros(115*1032/12,0);
    FinalResult10 = zeros(115*1032/12,0);
    FinalResult11 = zeros(115*1032/12,0);
    FinalResult12 = zeros(115*1032/12,0);

% Loop over each Excel file
for fileIdx = 1:length(fileList)
    filename = fileList(fileIdx).name;
    disp(['Processing ', filename]);
    
    % Read the data
    data = xlsread(filename);
    
    % Get number of rows and columns
    [nRows, nCols] = size(data);
    
    % Number of 12-row blocks
    nBlocks = floor(nRows / 12);
    
    % Initialize result matrix
    result = zeros(nBlocks, nCols);
    result1 = zeros(nBlocks, nCols*2);
    result2 = zeros(nBlocks, nCols*2);
    result3 = zeros(nBlocks, nCols*2);
    result4 = zeros(nBlocks, nCols*2);
    result5 = zeros(nBlocks, nCols*2);
    result6 = zeros(nBlocks, nCols*2);
    result7 = zeros(nBlocks, nCols*2);
    result8 = zeros(nBlocks, nCols*2);
    result9 = zeros(nBlocks, nCols*2);
    result10 = zeros(nBlocks, nCols*2);
    result11 = zeros(nBlocks, nCols*2);
    result12 = zeros(nBlocks, nCols*2);

    Result1 = zeros(0, 2);
    Result2 = zeros(0, 2);
    Result3 = zeros(0, 2);
    Result4 = zeros(0, 2);
    Result5 = zeros(0, 2);
    Result6 = zeros(0, 2);
    Result7 = zeros(0, 2);
    Result8 = zeros(0, 2);
    Result9 = zeros(0, 2);
    Result10 = zeros(0, 2);
    Result11 = zeros(0, 2);
    Result12 = zeros(0, 2);

    % Process each column
    for col = 1:nCols
        for blk = 1:nBlocks
            rows = (blk - 1) * 12 + 1 : blk * 12;
            result1(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result1(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 1, col);
            result2(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result2(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 2, col);
            result3(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result3(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 3, col);
            result4(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result4(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 4, col);
            result5(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result5(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 5, col);
            result6(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result6(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 6, col);
            result7(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result7(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 7, col);
            result8(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result8(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 8, col);
            result9(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result9(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 9, col);
            result10(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result10(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 10, col);
            result11(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result11(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 11, col);
            result12(blk, 2*(col-1)+1) = mean(data(rows, col));  % Replace with sum, std, etc. if needed
            result12(blk, 2*(col-1)+2) = data((blk - 1) * 12 + 12, col);
        end
    end

    % Loop over remaining columns in steps of 2
    for col = 1:2:nCols*2
        % Stack the next 2 columns under the existing result
        Result1 = [Result1; result1(:, col:col+1)];
        Result2 = [Result2; result2(:, col:col+1)];
        Result3 = [Result3; result3(:, col:col+1)];
        Result4 = [Result4; result4(:, col:col+1)];
        Result5 = [Result5; result5(:, col:col+1)];
        Result6 = [Result6; result6(:, col:col+1)];
        Result7 = [Result7; result7(:, col:col+1)];
        Result8 = [Result8; result8(:, col:col+1)];
        Result9 = [Result9; result9(:, col:col+1)];
        Result10 = [Result10; result10(:, col:col+1)];
        Result11 = [Result11; result11(:, col:col+1)];
        Result12 = [Result12; result12(:, col:col+1)];
    end

    % Stack the next 2 columns under the existing result
    FinalResult1 = [FinalResult1, Result1];
    FinalResult2 = [FinalResult2, Result2];
    FinalResult3 = [FinalResult3, Result3];
    FinalResult4 = [FinalResult4, Result4];
    FinalResult5 = [FinalResult5, Result5];
    FinalResult6 = [FinalResult6, Result6];
    FinalResult7 = [FinalResult7, Result7];
    FinalResult8 = [FinalResult8, Result8];
    FinalResult9 = [FinalResult9, Result9];
    FinalResult10 = [FinalResult10, Result10];
    FinalResult11 = [FinalResult11, Result11];
    FinalResult12 = [FinalResult12, Result12];
end

%%%%%%%Be careful that when you are runing model again it will read all the
%%%%%%%results as the input, SO DELET RESULTS BEFORE RUNING AGAIN!!!!
writematrix(FinalResult1,  'CMIP_Corrected_Future_ssp585_Month1.xlsx');
writematrix(FinalResult2,  'CMIP_Corrected_Future_ssp585_Month2.xlsx');
writematrix(FinalResult3,  'CMIP_Corrected_Future_ssp585_Month3.xlsx');
writematrix(FinalResult4,  'CMIP_Corrected_Future_ssp585_Month4.xlsx');
writematrix(FinalResult5,  'CMIP_Corrected_Future_ssp585_Month5.xlsx');
writematrix(FinalResult6,  'CMIP_Corrected_Future_ssp585_Month6.xlsx');
writematrix(FinalResult7,  'CMIP_Corrected_Future_ssp585_Month7.xlsx');
writematrix(FinalResult8,  'CMIP_Corrected_Future_ssp585_Month8.xlsx');
writematrix(FinalResult9,  'CMIP_Corrected_Future_ssp585_Month9.xlsx');
writematrix(FinalResult10, 'CMIP_Corrected_Future_ssp585_Month10.xlsx');
writematrix(FinalResult11, 'CMIP_Corrected_Future_ssp585_Month11.xlsx');
writematrix(FinalResult12, 'CMIP_Corrected_Future_ssp585_Month12.xlsx');

