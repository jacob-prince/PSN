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
    % Diverging color maps with a dark center, one per kind of matrix (the Python anchors)
    st.cmaps.covariance = hexes({'9EB0FF', '6CA9E6', '3E90BC', '286886', '1A4256', '11212A', '190C09', ...
                                 '310F00', '501803', '7D341E', 'A85A4A', 'D2837A', 'FFADAD'});
    st.cmaps.data = hexes({'CCFFFF', '00FFFF', '0000FF', '000000', 'FF0000', 'FFFF00', 'FFFFCC'});
    st.cmaps.denoiser = hexes({'FFCDFD', 'DE93D2', 'BD63AA', '923E80', '5C244F', '2C1625', '1A1513', ...
                               '1F2612', '36491A', '527227', '6E9737', '92C65D', 'BEFDA5'});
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
