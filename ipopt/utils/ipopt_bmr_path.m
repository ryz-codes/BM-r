function ipopt_bmr_path()
% IPOPT_BMR_PATH  Put the IPOPT version of BM-r and the shared MNIST data on
% the search path, and check that no function of the original MATLAB + Knitro
% code at the repository root shadows it.
%
% The repository root keeps the original MATLAB + Knitro implementation. Its
% solver files have the same names as the files in this folder. MATLAB and
% Octave resolve a function in the current folder before the search path, so
% run the IPOPT version from this folder:
%
%   cd ipopt
%   run_bm_l2
here = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(here,'..','MNIST'),fullfile(here,'utils'),here);
names = {'bm_l2','bm_linf','bm_full_l2','bm_full_linf','get_bound_l2', ...
    'get_bound_linf','lp_full_l2','lp_full_linf','pgd_l2','pgd_linf','check_inputs'};
for k = 1:numel(names)
    found = which(names{k});
    if ~strncmp(found,here,numel(here))
        error('BMr:ipoptPath',['%s resolves to %s, not to the IPOPT version in %s. ', ...
            'Change the current folder to %s and run again.'],names{k},found,here,here);
    end
end
end
