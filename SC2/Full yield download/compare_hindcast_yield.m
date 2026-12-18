%% Compare Ethiopia's ERA5 maize hindcast with harmonized observations.
% Requires Mapping Toolbox to read the supplied administrative boundaries.
% June is the fixed planting-date scenario in the hindcast reports.
outputFolder = fileparts(mfilename('fullpath'));
hindcastFolder = fullfile(fileparts(outputFolder), ...
    '2_Hindcast_ERA5_79-14_12 segments_Results');
download = dir(fullfile(outputFolder, 'doi_10_5061_dryad_vq83bk42w__v*'));
assert(isscalar(download), 'Expected one extracted Full Yield dataset.');
dataFolder = fullfile(download.folder, download.name);
csvFile = fullfile(dataFolder, 'hvstat_africa_data_v1.2.csv');
shapeFile = fullfile(dataFolder, 'hvstat_africa_boundary_v1.2_shp', ...
    'hvstat_africa_boundary_v1.2.shp');

obs = readtable(csvFile, 'TextType', 'string');
obs = obs(obs.country_code == "ET" & obs.product == "Maize" & ...
    obs.season_name == "Meher" & obs.crop_production_system == "All (PS)" & ...
    isfinite(obs.yield) & obs.yield >= 0 & isfinite(obs.area) & obs.area > 0, :);
assert(height(unique(obs(:, {'fnid','harvest_year'}))) == height(obs), ...
    'Duplicate observations for an administrative unit and harvest year.');

boundaries = shaperead(shapeFile, 'UseGeoCoords', true, 'Selector', ...
    {@(id) any(string(id) == obs.fnid), 'fnid'});
boundaryIds = string({boundaries.fnid})';
assert(all(ismember(obs.fnid, boundaryIds)), 'Missing observed-unit boundaries.');

reports = dir(fullfile(hindcastFolder, 'Seg*', 'Report_6Month_ERA5_*_GIS.xlsx'));
assert(numel(reports) == 12, 'Expected one annual-yield report per segment.');
pieces = cell(numel(reports), 1);
for i = 1:numel(reports)
    report = readtable(fullfile(reports(i).folder, reports(i).name), 'UseExcel', false);
    columns = string(report.Properties.VariableNames);
    columns = columns(startsWith(columns, "June_"));
    assert(numel(columns) == 3, 'Expected three June yield columns in %s.', reports(i).name);
    years = str2double(extractAfter(columns, "June_"));
    mask = readtable(fullfile(reports(i).folder, 'GIS_Maps', 'Mask_Zero.xlsx'), ...
        'UseExcel', false);
    [found, maskRow] = ismembertol([report.Latitude, report.Longitude], ...
        [mask.Latitude, mask.Longitude], 1e-8, 'ByRows', true, 'DataScale', 1);
    assert(all(found), 'Mask coordinates do not cover %s.', reports(i).name);
    keep = mask.Max_Yield(maskRow) > 0;
    activeGrid = report(keep, :);
    prediction = activeGrid{:, cellstr(columns)} / 1000; % kg/ha to t/ha
    segment = cell(numel(boundaries), 1);
    for j = 1:numel(boundaries)
        inside = inpolygon(activeGrid.Longitude, activeGrid.Latitude, ...
            boundaries(j).Lon, boundaries(j).Lat);
        count = sum(isfinite(prediction(inside, :)), 1);
        average = mean(prediction(inside, :), 1, 'omitnan');
        segment{j} = table(repmat(boundaryIds(j), numel(years), 1), years(:), ...
            average(:), count(:), 'VariableNames', ...
            {'fnid','harvest_year','Predicted_t_ha','GridPoints'});
    end
    pieces{i} = vertcat(segment{:});
end

pred = vertcat(pieces{:});
pred = pred(pred.GridPoints > 0, :);
assert(height(unique(pred(:, {'fnid','harvest_year'}))) == height(pred), ...
    'Duplicate predicted administrative unit-years.');
obs = renamevars(obs(:, {'fnid','harvest_year','admin_1','admin_2','area','yield','qc_flag'}), ...
    {'area','yield'}, {'HarvestedArea_ha','Observed_t_ha'});
pairs = sortrows(innerjoin(obs, pred, 'Keys', {'fnid','harvest_year'}), ...
    {'harvest_year','fnid'});
assert(~isempty(pairs), 'The model and observations have no matching unit-years.');
pairs.Error_t_ha = pairs.Predicted_t_ha - pairs.Observed_t_ha;

% Apply the same observed harvested-area weights to both series each year.
[group, year] = findgroups(pairs.harvest_year);
area = splitapply(@sum, pairs.HarvestedArea_ha, group);
observed = splitapply(@sum, pairs.Observed_t_ha .* pairs.HarvestedArea_ha, group) ./ area;
predicted = splitapply(@sum, pairs.Predicted_t_ha .* pairs.HarvestedArea_ha, group) ./ area;
count = splitapply(@numel, pairs.Observed_t_ha, group);
annual = table(year, observed, predicted, count, area, 'VariableNames', ...
    {'Year','Observed_t_ha','Predicted_t_ha','MatchedUnits','HarvestedArea_ha'});
metrics = [yieldMetrics("Administrative unit-year", pairs.Observed_t_ha, pairs.Predicted_t_ha); ...
    yieldMetrics("Annual harvested-area-weighted mean", observed, predicted)];
writetable(pairs, fullfile(outputFolder, 'hindcast_matched_yield.csv'));
writetable(annual, fullfile(outputFolder, 'hindcast_annual_yield.csv'));
writetable(metrics, fullfile(outputFolder, 'hindcast_yield_metrics.csv'));

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 700 620]);
ax = axes(f);
scatter(ax, pairs.Observed_t_ha, pairs.Predicted_t_ha, 20, [0.10 0.42 0.64], ...
    'filled', 'MarkerFaceAlpha', 0.35);
hold(ax, 'on');
upper = max([pairs.Observed_t_ha; pairs.Predicted_t_ha]) * 1.05;
plot(ax, [0 upper], [0 upper], '--', 'Color', [0.35 0.35 0.35]);
axis(ax, 'square');
xlim(ax, [0 upper]); ylim(ax, [0 upper]); grid(ax, 'on');
xlabel(ax, 'Observed Meher maize yield (t/ha)');
ylabel(ax, 'June hindcast maize yield (t/ha)');
title(ax, sprintf('Ethiopia maize yield | %d matched unit-years', height(pairs)));
exportgraphics(f, fullfile(outputFolder, 'hindcast_yield_scatter.png'), 'Resolution', 200);
close(f);

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 900 460]);
ax = axes(f);
plotYears = (min(year):max(year))';
[~, position] = ismember(year, plotYears);
series = nan(numel(plotYears), 2);
series(position, :) = [observed, predicted]; % Break lines in years without a match.
plot(ax, plotYears, series(:, 1), '-o', 'Color', [0.10 0.42 0.64], 'LineWidth', 1.5);
hold(ax, 'on');
plot(ax, plotYears, series(:, 2), '-s', 'Color', [0.77 0.31 0.12], 'LineWidth', 1.5);
grid(ax, 'on');
xlabel(ax, 'Harvest year'); ylabel(ax, 'Maize yield (t/ha)');
title(ax, 'Annual harvested-area-weighted yield across matched units');
legend(ax, 'Observed Meher', 'June hindcast', 'Location', 'best');
exportgraphics(f, fullfile(outputFolder, 'hindcast_yield_annual.png'), 'Resolution', 200);
close(f);
disp(metrics);
fprintf('Matched %d units in %d years (%d–%d).\n', numel(unique(pairs.fnid)), ...
    numel(year), min(year), max(year));

function results = yieldMetrics(scale, observed, predicted)
    errorValue = predicted - observed;
    n = numel(observed);
    rmse = sqrt(mean(errorValue.^2));
    mae = mean(abs(errorValue));
    bias = mean(errorValue);
    r = NaN;
    if n > 1 && std(observed) > 0 && std(predicted) > 0
        correlation = corrcoef(observed, predicted);
        r = correlation(1, 2);
    end
    nse = NaN;
    totalSquares = sum((observed - mean(observed)).^2);
    if totalSquares > 0
        nse = 1 - sum(errorValue.^2) / totalSquares;
    end
    percentBias = NaN;
    if sum(observed) > 0
        percentBias = 100 * sum(errorValue) / sum(observed);
    end
    results = table(scale, n, rmse, mae, bias, percentBias, r, r^2, nse, ...
        'VariableNames', {'Scale','N','RMSE_t_ha','MAE_t_ha','Bias_t_ha', ...
        'PercentBias','PearsonR','PearsonR_squared','NSE'});
end
