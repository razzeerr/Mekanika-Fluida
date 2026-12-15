clear;
clc;
close all;

%% Parameter simulasi
H = 0.01;             % Jarak antarpelat (m)
G = 100.0;             % Gradien tekanan (Pa/m)
totalTime = 2.0;       % Durasi simulasi (s)
nSpace = 61;           % Jumlah titik ruang
nTime = 500;           % Jumlah langkah waktu
nTerms = 101;          % Jumlah suku ganjil solusi analitik

%% Properti fluida contoh
fluidNames = {'Air', 'Oli', 'Gliserin'};
rhoList = [998.0, 891.0, 1260.0];        % kg/m^3
muList = [1.002e-3, 0.29, 1.50];         % Pa s

%% Grid ruang dan waktu
y = linspace(0, H, nSpace)';
t = linspace(0, totalTime, nTime + 1);

dy = y(2) - y(1);
dt = t(2) - t(1);
nInner = nSpace - 2;

%% Grafik respons garis tengah
figure('Name', 'Respons Garis Tengah');
hold on;
grid on;

%% Simulasi setiap fluida
for f = 1:numel(fluidNames)

    rho = rhoList(f);
    mu = muList(f);
    nu = mu / rho;

    r = nu * dt / dy^2;

    % Matriks ruas kiri Crank-Nicolson.
    mainA = (1 + r) * ones(nInner, 1);
    offA = (-0.5 * r) * ones(nInner - 1, 1);

    A = diag(mainA) ...
        + diag(offA, 1) ...
        + diag(offA, -1);

    % Matriks ruas kanan Crank-Nicolson.
    mainB = (1 - r) * ones(nInner, 1);
    offB = (0.5 * r) * ones(nInner - 1, 1);

    B = diag(mainB) ...
        + diag(offB, 1) ...
        + diag(offB, -1);

    % Matriks kecepatan:
    % baris = posisi ruang, kolom = waktu.
    U = zeros(nSpace, nTime + 1);

    source = G * dt / rho;

    % Integrasi waktu.
    for k = 1:nTime
        oldInterior = U(2:end-1, k);

        rhs = B * oldInterior ...
            + source * ones(nInner, 1);

        U(2:end-1, k + 1) = A \ rhs;

        % Kondisi tanpa selip pada kedua dinding.
        U(1, k + 1) = 0;
        U(end, k + 1) = 0;
    end

    %% Besaran ringkasan
    characteristicTime = H^2 / nu;
    steadyCenter = G * H^2 / (8 * mu);

    centerIndex = round((nSpace + 1) / 2);
    centerVelocity = U(centerIndex, :);

    threshold = 0.99 * steadyCenter;
    index99 = find(centerVelocity >= threshold, 1, 'first');

    if isempty(index99)
        t99 = NaN;
    else
        t99 = t(index99);
    end

    %% Solusi analitik pada waktu akhir
    yFinal = y;
    tFinal = t(end);

    steadyProfile = ...
        G .* yFinal .* (H - yFinal) ./ (2 * mu);

    transientSeries = zeros(size(yFinal));

    for n = 1:2:nTerms
        transientSeries = transientSeries ...
            + sin(n * pi .* yFinal ./ H) ...
            ./ n^3 ...
            .* exp(-n^2 * pi^2 * nu * tFinal / H^2);
    end

    analyticalFinal = steadyProfile ...
        - 4 * G * H^2 / (mu * pi^3) .* transientSeries;

    rmsError = sqrt(mean((U(:, end) - analyticalFinal).^2));

    %% Cetak hasil ke Command Window
    fprintf('\n%s\n', fluidNames{f});
    fprintf('rho                 = %.6g kg/m^3\n', rho);
    fprintf('mu                  = %.6g Pa s\n', mu);
    fprintf('nu                  = %.6e m^2/s\n', nu);
    fprintf('tc                  = %.6g s\n', characteristicTime);
    fprintf('umax tunak          = %.6e m/s\n', steadyCenter);

    if isnan(t99)
        fprintf('t99                 = belum tercapai dalam durasi simulasi\n');
    else
        fprintf('t99                 = %.6g s\n', t99);
    end

    fprintf('RMS akhir           = %.6e m/s\n', rmsError);

    %% Plot respons garis tengah
    plot(t, centerVelocity, ...
        'LineWidth', 1.5, ...
        'DisplayName', fluidNames{f});

    %% Plot profil kecepatan pada lima waktu
    figure('Name', ['Profil Kecepatan - ', fluidNames{f}]);
    hold on;
    grid on;

    timeIndices = unique(round(linspace(1, nTime + 1, 5)));

    for j = 1:numel(timeIndices)
        idx = timeIndices(j);

        plot(U(:, idx), y, ...
            'LineWidth', 1.3, ...
            'DisplayName', sprintf('t = %.4g s', t(idx)));
    end

    xlabel('Kecepatan u (m/s)');
    ylabel('Posisi y (m)');
    title(['Profil kecepatan - ', fluidNames{f}]);
    legend('Location', 'best');

    %% Perbandingan numerik dan analitik pada waktu akhir
    figure('Name', ['Perbandingan - ', fluidNames{f}]);
    plot(U(:, end), y, 'o-', ...
        'LineWidth', 1.2, ...
        'DisplayName', 'Crank-Nicolson');
    hold on;
    plot(analyticalFinal, y, '--', ...
        'LineWidth', 1.5, ...
        'DisplayName', 'Solusi analitik');
    grid on;

    xlabel('Kecepatan u (m/s)');
    ylabel('Posisi y (m)');
    title(['Perbandingan profil akhir - ', fluidNames{f}]);
    legend('Location', 'best');
end

%% Rapikan grafik respons garis tengah
xlabel('Waktu (s)');
ylabel('Kecepatan garis tengah (m/s)');
title('Respons transien kecepatan garis tengah');
legend('Location', 'best');
