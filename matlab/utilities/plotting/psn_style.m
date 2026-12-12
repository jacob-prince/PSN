function st = psn_style(ax)
% PSN_STYLE  Shared look of the PSN figures.
%
%   st = psn_style()      returns colors, names and font sizes.
%   psn_style(ax)         applies the axes style: small sans-serif type, left and bottom
%                         spines only, ticks out, light grid lines.

    st.fs_title = 8.5; st.fs_sub = 6.5; st.fs_label = 7; st.fs_tick = 6; st.fs_legend = 6; st.fs_fig = 9;
    st.font = 'Helvetica Neue';
    if ~any(strcmp(listfonts, st.font)), st.font = 'Helvetica'; end
    st.names = struct('signal_truncation', 'Signal-PC truncation', 'signal_shrinkage', 'Signal-PC shrinkage', ...
                      'snr_truncation', 'SNR truncation', 'snr_shrinkage', 'SNR shrinkage');
    st.colors = struct('signal_truncation', hex('5C7CFA'), 'signal_shrinkage', hex('2B8A3E'), ...
                       'snr_truncation', hex('7A4EAB'), 'snr_shrinkage', hex('E8590C'));
    st.custom = hex('222222'); st.trial_average = hex('B8B8B8');
    st.signal = hex('2A9D8F'); st.noise = hex('E63946'); st.weight = hex('222222');
    % Diverging color maps with white at zero, one per kind of matrix (the Python anchors)
    st.cmaps.covariance = hexes({'053061', '1C5C9F', '3783BB', '6BACD1', 'A7D0E4', 'D7E8F1', 'F7F6F6', ...
        'FCDFCF', 'F7B799', 'E48066', 'C94741', 'A51429', '67001F'});
    st.cmaps.data = hexes({'2D004B', '4D207D', '70589F', '9990BF', 'BFBBDA', 'DDDFED', 'F7F7F6', ...
        'FDE4C0', 'FDC57F', 'EE9B39', 'D0730F', 'AA5306', '7F3B08'});
    st.cmaps.denoiser = hexes({'543005', '824B09', 'AD7021', 'CEA053', 'E7CF94', 'F6EACB', 'F5F5F4', ...
        'CEECE8', '98D7CD', '5BB3A8', '23867E', '015F56', '003C30'});
    if nargin > 0
        set(ax, 'FontName', st.font, 'FontSize', st.fs_tick, 'LineWidth', 0.8, 'TickDir', 'out', ...
                'TickLength', [0.02 0.02], 'Box', 'off', 'GridColor', hex('888888'), 'GridAlpha', 0.35, ...
                'XColor', 'k', 'YColor', 'k', 'Layer', 'top');
    end
end

function M = hexes(list)
    M = cell2mat(cellfun(@hex, list(:), 'UniformOutput', false));
end

function c = hex(s)
    c = [hex2dec(s(1:2)), hex2dec(s(3:4)), hex2dec(s(5:6))] / 255;
end
