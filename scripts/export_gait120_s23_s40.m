% Export native EMG and MOT data using the v0.7.0 RAW_CACHE schema.
root = fileparts(fileparts(mfilename('fullpath')));
data_root = 'D:/FDUROP/2025Gait120';
outdir = fullfile(root, 'runs', '_cache_gait120_s23_s40');
if ~isfolder(outdir)
    mkdir(outdir);
end
scenes = {'LevelWalking', 'SlopeAscent', 'SlopeDescent', 'StairAscent', 'StairDescent'};
complete_subjects = cell(1, 18);
complete_count = 0;
for subject_id = 23:40
    subject = sprintf('S%03d', subject_id);
    first = 10 * floor((subject_id - 1) / 10) + 1;
    subject_root = fullfile(data_root, sprintf('Gait120_%03d_to_%03d', first, first + 9), subject);
    raw_path = fullfile(subject_root, 'EMG', 'RawData.mat');
    try
        raw = load(raw_path, scenes{:});
    catch fault
        fprintf(2, 'SKIP %s: %s\n', subject, fault.message);
        continue
    end
    count = 0;
    for scene_index = 1:numel(scenes)
        scene = scenes{scene_index};
        for trial_index = 1:5
            trial = sprintf('Trial%02d', trial_index);
            output = fullfile(outdir, sprintf('%s_%s_%s.mat', subject, scene, trial));
            if isfile(output)
                fprintf('EXISTS %s/%s/%s\n', subject, scene, trial);
                count = count + 1;
                continue
            end
            try
                trial_root = fullfile(subject_root, 'JointAngle', scene, trial);
                record = export_trial(raw.(scene).(trial), subject_id, scene, trial, raw_path, trial_root);
                publish_trial(record, output, outdir);
                count = count + 1;
            catch fault
                fprintf(2, 'SKIP %s/%s/%s: %s\n', subject, scene, trial, fault.message);
            end
        end
    end
    fprintf('%s: %d/25 cached trials\n', subject, count);
    if count == 25
        complete_count = complete_count + 1;
        complete_subjects{complete_count} = subject;
    end
end
fprintf('%d subjects with 25 cached trials: %s\n', complete_count, strjoin(complete_subjects(1:complete_count), ', '));

function publish_trial(record, output, outdir)
    intermediate = [tempname(outdir) '.mat'];
    cleanup = onCleanup(@() delete_temporary(intermediate));
    save(intermediate, '-struct', 'record', '-v7');
    assert(~isfile(output), 'Cache already exists at %s.', output);
    [ok, message] = movefile(intermediate, output);
    assert(ok, 'Could not publish %s: %s', output, message);
end

function delete_temporary(path)
    if isfile(path)
        delete(path);
    end
end

function record = export_trial(trial, subject_id, scene, trial_name, source_path, trial_root)
    emg_raw = double(table2array(trial.EMGs_raw));
    total_frame = double(reshape(trial.TotalFrame, 1, []));
    assert(numel(total_frame) == 2 && all(isfinite(total_frame)) && ...
        all(total_frame == fix(total_frame)) && total_frame(2) >= total_frame(1), ...
        'TotalFrame must contain an ordered inclusive integer range.');
    assert(isequal(size(emg_raw), [20 * (diff(total_frame) + 1), 12]) && all(isfinite(emg_raw(:))), ...
        'EMGs_raw must contain 20 finite samples per motion frame and 12 channels.');
    files = dir(trial_root);
    assert(isscalar(trial.nSteps) && isfinite(trial.nSteps) && trial.nSteps >= 1 && ...
        trial.nSteps == fix(trial.nSteps), 'nSteps must be a positive integer.');
    steps = repmat(struct('name', '', 'target_frame', [], 'time_s', [], 'motion_deg', []), 1, trial.nSteps);
    for index = 1:trial.nSteps
        name = sprintf('Step%02d', index);
        target_frame = double(reshape(trial.(name).TargetFrame, 1, []));
        assert(numel(target_frame) == 2 && all(isfinite(target_frame)) && ...
            all(target_frame == fix(target_frame)) && target_frame(1) >= total_frame(1) && ...
            target_frame(2) <= total_frame(2) && diff(target_frame) >= 1, ...
            '%s.TargetFrame must be an inclusive integer interval within TotalFrame.', name);
        file = files(strcmpi({files.name}, [name '.mot']) & ~[files.isdir]);
        assert(isscalar(file), 'Expected one MOT file for %s.', name);
        [time_s, motion_deg] = read_mot(fullfile(trial_root, file.name));
        assert(numel(time_s) == diff(target_frame) + 1, '%s MOT rows must match TargetFrame.', name);
        steps(index) = struct('name', name, 'target_frame', target_frame, ...
            'time_s', time_s, 'motion_deg', motion_deg);
    end
    record = struct('subject_id', subject_id, 'scene', scene, 'trial_name', trial_name, ...
        'source_path', source_path, 'emg_raw', emg_raw, ...
        'channel_names', {trial.EMGs_raw.Properties.VariableNames}, 'total_frame', total_frame, ...
        'emg_fs_hz', 2000, 'motion_fs_hz', 100, 'steps', steps);
end

function [time_s, motion_deg] = read_mot(path)
    fid = fopen(path, 'rt');
    assert(fid >= 0, 'Cannot open MOT file %s.', path);
    close_file = onCleanup(@() fclose(fid));
    line = fgetl(fid);
    is_radians = false;
    while ischar(line) && ~strcmpi(strtrim(line), 'endheader')
        is_radians = is_radians || strcmpi(strtrim(line), 'inDegrees=no');
        line = fgetl(fid);
    end
    assert(ischar(line) && ~is_radians, 'Expected an endheader and degree angles in %s.', path);
    line = fgetl(fid);
    while ischar(line) && isempty(strtrim(line))
        line = fgetl(fid);
    end
    assert(ischar(line), 'Missing MOT column header in %s.', path);
    labels = strsplit(strtrim(line));
    [found, columns] = ismember({'time', 'hip_flexion_r', 'knee_angle_r'}, labels);
    assert(all(found), 'Missing required MOT columns in %s.', path);
    rows = textscan(fid, repmat('%f', 1, numel(labels)), 'CollectOutput', true, 'ReturnOnError', false);
    time_s = rows{1}(:, columns(1));
    motion_deg = rows{1}(:, columns(2:3));
    assert(~isempty(time_s) && all(isfinite(time_s)) && all(abs(diff(time_s) - 0.01) < 1e-5) && ...
        all(isfinite(motion_deg(:))), 'Expected finite 100 Hz time and right hip/knee angles in %s.', path);
end
