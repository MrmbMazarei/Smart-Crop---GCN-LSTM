clc;
clear all;
close all;

Year_In_Patch = 84/28;   % = 3

% List all Excel input files ONCE (so we don't read outputs later)
fileList = dir('*.xlsx');
% Remove temp Excel files (and make sure we don't later read our outputs)
fileList = fileList(~startsWith({fileList.name}, '~$'));

% Path to the yielding helper files
yieldDir = fullfile(pwd, 'First_Second_Half_Yielding');

for Patch = 1:28
    fprintf('\n=== Processing Patch %d ===\n', Patch);

    % Prepare output folder: Seg_<patchnumber>
    outDir = fullfile(pwd, sprintf('Seg_%d', Patch));
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end

    % Initialize accumulators for this patch
    FinalResult1  = zeros(690,0);
    FinalResult2  = zeros(690,0);
    FinalResult3  = zeros(690,0);
    FinalResult4  = zeros(690,0);
    FinalResult5  = zeros(690,0);
    FinalResult6  = zeros(690,0);
    FinalResult7  = zeros(690,0);
    FinalResult8  = zeros(690,0);
    FinalResult9  = zeros(690,0);
    FinalResult10 = zeros(690,0);
    FinalResult11 = zeros(690,0);
    FinalResult12 = zeros(690,0);

    % -------- Main aggregation over all input files --------
    for fileIdx = 1:length(fileList)
        filename = fileList(fileIdx).name;
        disp(['Processing ', filename]);

        % Read the data
        data = xlsread(filename);

        % Slice rows for this Patch
        r1 = (Patch-1)*12*Year_In_Patch + 1;
        r2 =  Patch   *12*Year_In_Patch;
        data = data(r1:r2, :);

        % Get number of rows and columns
        [nRows, nCols] = size(data);

        % Number of 12-row blocks
        nBlocks = floor(nRows / 12);

        % Initialize per-file result holders
        result1  = zeros(nBlocks, nCols*2);
        result2  = zeros(nBlocks, nCols*2);
        result3  = zeros(nBlocks, nCols*2);
        result4  = zeros(nBlocks, nCols*2);
        result5  = zeros(nBlocks, nCols*2);
        result6  = zeros(nBlocks, nCols*2);
        result7  = zeros(nBlocks, nCols*2);
        result8  = zeros(nBlocks, nCols*2);
        result9  = zeros(nBlocks, nCols*2);
        result10 = zeros(nBlocks, nCols*2);
        result11 = zeros(nBlocks, nCols*2);
        result12 = zeros(nBlocks, nCols*2);

        % Process each column
        for col = 1:nCols
            for blk = 1:nBlocks
                rows = (blk - 1)*12 + (1:12);
                meanVal = mean(data(rows, col));   % monthly mean across the 12 rows

                result1(blk,  2*(col-1)+1)  = meanVal; result1(blk,  2*(col-1)+2)  = data(rows(1),  col);
                result2(blk,  2*(col-1)+1)  = meanVal; result2(blk,  2*(col-1)+2)  = data(rows(2),  col);
                result3(blk,  2*(col-1)+1)  = meanVal; result3(blk,  2*(col-1)+2)  = data(rows(3),  col);
                result4(blk,  2*(col-1)+1)  = meanVal; result4(blk,  2*(col-1)+2)  = data(rows(4),  col);
                result5(blk,  2*(col-1)+1)  = meanVal; result5(blk,  2*(col-1)+2)  = data(rows(5),  col);
                result6(blk,  2*(col-1)+1)  = meanVal; result6(blk,  2*(col-1)+2)  = data(rows(6),  col);
                result7(blk,  2*(col-1)+1)  = meanVal; result7(blk,  2*(col-1)+2)  = data(rows(7),  col);
                result8(blk,  2*(col-1)+1)  = meanVal; result8(blk,  2*(col-1)+2)  = data(rows(8),  col);
                result9(blk,  2*(col-1)+1)  = meanVal; result9(blk,  2*(col-1)+2)  = data(rows(9),  col);
                result10(blk, 2*(col-1)+1)  = meanVal; result10(blk, 2*(col-1)+2)  = data(rows(10), col);
                result11(blk, 2*(col-1)+1)  = meanVal; result11(blk, 2*(col-1)+2)  = data(rows(11), col);
                result12(blk, 2*(col-1)+1)  = meanVal; result12(blk, 2*(col-1)+2)  = data(rows(12), col);
            end
        end

        % Stack pairs of columns under each other
        Result1  = zeros(0, 2);  Result2  = zeros(0, 2);  Result3  = zeros(0, 2);
        Result4  = zeros(0, 2);  Result5  = zeros(0, 2);  Result6  = zeros(0, 2);
        Result7  = zeros(0, 2);  Result8  = zeros(0, 2);  Result9  = zeros(0, 2);
        Result10 = zeros(0, 2);  Result11 = zeros(0, 2);  Result12 = zeros(0, 2);

        for col = 1:2:nCols*2
            Result1  = [Result1;  result1(:,  col:col+1)];
            Result2  = [Result2;  result2(:,  col:col+1)];
            Result3  = [Result3;  result3(:,  col:col+1)];
            Result4  = [Result4;  result4(:,  col:col+1)];
            Result5  = [Result5;  result5(:,  col:col+1)];
            Result6  = [Result6;  result6(:,  col:col+1)];
            Result7  = [Result7;  result7(:,  col:col+1)];
            Result8  = [Result8;  result8(:,  col:col+1)];
            Result9  = [Result9;  result9(:,  col:col+1)];
            Result10 = [Result10; result10(:, col:col+1)];
            Result11 = [Result11; result11(:, col:col+1)];
            Result12 = [Result12; result12(:, col:col+1)];
        end

        % Append to final accumulators
        FinalResult1  = [FinalResult1,  Result1];
        FinalResult2  = [FinalResult2,  Result2];
        FinalResult3  = [FinalResult3,  Result3];
        FinalResult4  = [FinalResult4,  Result4];
        FinalResult5  = [FinalResult5,  Result5];
        FinalResult6  = [FinalResult6,  Result6];
        FinalResult7  = [FinalResult7,  Result7];
        FinalResult8  = [FinalResult8,  Result8];
        FinalResult9  = [FinalResult9,  Result9];
        FinalResult10 = [FinalResult10, Result10];
        FinalResult11 = [FinalResult11, Result11];
        FinalResult12 = [FinalResult12, Result12];
    end

    % -------- Append the extra yielding file depending on odd/even patch --------
    if mod(Patch, 2) == 1
        yieldFile = fullfile(yieldDir, 'Yielding_Sec_Half.xlsx');   % odd
    else
        yieldFile = fullfile(yieldDir, 'Yielding_First_Half.xlsx'); % even
    end

    if ~isfile(yieldFile)
        warning('Yielding file not found: %s. Skipping append for Patch %d.', yieldFile, Patch);
        Y = [];
    else
        Y = readmatrix(yieldFile);
    end

    % If we have yielding data, horizontally CONCAT to each FinalResult#
    if ~isempty(Y)
        % Match row counts (truncate to the shortest)
        tgtRows = size(FinalResult1, 1);
        yRows   = size(Y, 1);
        useRows = min(tgtRows, yRows);
        if yRows ~= tgtRows
            warning('Row mismatch (FinalResult vs Yielding): using first %d rows.', useRows);
        end
        Yuse = Y(1:useRows, :);

        FinalResult1  = [FinalResult1(1:useRows, :),  Yuse];
        FinalResult2  = [FinalResult2(1:useRows, :),  Yuse];
        FinalResult3  = [FinalResult3(1:useRows, :),  Yuse];
        FinalResult4  = [FinalResult4(1:useRows, :),  Yuse];
        FinalResult5  = [FinalResult5(1:useRows, :),  Yuse];
        FinalResult6  = [FinalResult6(1:useRows, :),  Yuse];
        FinalResult7  = [FinalResult7(1:useRows, :),  Yuse];
        FinalResult8  = [FinalResult8(1:useRows, :),  Yuse];
        FinalResult9  = [FinalResult9(1:useRows, :),  Yuse];
        FinalResult10 = [FinalResult10(1:useRows, :), Yuse];
        FinalResult11 = [FinalResult11(1:useRows, :), Yuse];
        FinalResult12 = [FinalResult12(1:useRows, :), Yuse];
    end

    % -------- Write outputs for this Patch into its folder --------
    writematrix(FinalResult1,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month1.xlsx',  Patch)));
    writematrix(FinalResult2,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month2.xlsx',  Patch)));
    writematrix(FinalResult3,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month3.xlsx',  Patch)));
    writematrix(FinalResult4,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month4.xlsx',  Patch)));
    writematrix(FinalResult5,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month5.xlsx',  Patch)));
    writematrix(FinalResult6,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month6.xlsx',  Patch)));
    writematrix(FinalResult7,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month7.xlsx',  Patch)));
    writematrix(FinalResult8,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month8.xlsx',  Patch)));
    writematrix(FinalResult9,  fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month9.xlsx',  Patch)));
    writematrix(FinalResult10, fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month10.xlsx', Patch)));
    writematrix(FinalResult11, fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month11.xlsx', Patch)));
    writematrix(FinalResult12, fullfile(outDir, sprintf('CMIP_ssp370_2017_2100_Patch%d_Month12.xlsx', Patch)));

    fprintf('Saved results for Patch %d in folder %s\n', Patch, outDir);
end

fprintf('\nAll patches processed.\n');
