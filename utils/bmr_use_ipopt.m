function [use_ipopt, Params] = bmr_use_ipopt(Params)
% BMR_USE_IPOPT  Select the solver for the BM-r entry points.
%
% Params.Solver may be 'knitro' (the original implementation), 'ipopt' (the
% open-source version in ipopt/) or 'auto' (the default: Knitro when its
% MATLAB interface knitro_nlp is installed, IPOPT otherwise). The Solver
% field is removed from the returned Params, so neither implementation sees it.
solver = 'auto';
if isstruct(Params) && isfield(Params,'Solver')
    solver = lower(Params.Solver);
    Params = rmfield(Params,'Solver');
end
switch solver
    case 'knitro'
        use_ipopt = false;
    case 'ipopt'
        use_ipopt = true;
    case 'auto'
        use_ipopt = ~any(exist('knitro_nlp') == [2 3]); %#ok<EXIST>
    otherwise
        error('BMr:solver','Params.Solver must be ''knitro'', ''ipopt'' or ''auto''.');
end
if use_ipopt && ~any(exist('bm_l2_ipopt') == [2 3]) %#ok<EXIST>
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'ipopt'),fullfile(root,'ipopt','utils'));
end
end
