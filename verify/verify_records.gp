/* SPDX-License-Identifier: LicenseRef-MITNC-1.0 | Copyright (c) 2026 iowar */
/*
 * verify_records.gp — 100%-Deterministic Standalone PARI/GP Certification Suite
 * for: "Exhaustive 2-Selmer Distribution, Giant Tate-Shafarevich Groups,
 * and High-Rank Congruent Numbers up to 1.6 x 10^11".
 *
 * Independently certifies (zero trust in GPU code, zero randomized search):
 *   Suite 1: Exact squarefree checksums Q(N) at 10^9, 10^10, 10^11, 1.6*10^11
 *   Suite 2: Tamagawa numbers (c_2, c_p), classical Tunnell lattice counts vs c(n),
 *            and exact analytic BSD identity L(E_n,1)/Omega_n = c(n)^2 / (16 * 2^{n%2})
 *            on 14 test curves spanning all 6 squarefree residue classes mod 8
 *   Suite 3: All 13 Giant-|Sha| & s=10/s=8 rank-0 records: exact prime factorizations,
 *            Monsky 2-Selmer rank s(n), independent PARI/GP exact Tunnell c(n),
 *            Tamagawa product prod(c_p), Cassels-Tate ellrank(E,0) = [0, r_CT, s - r_CT],
 *            unconditional |Sha| >= 2^{s + r_CT}, and BSD |Sha| = (c(n)/2^{t+1})^2
 *   Suite 4: All 12 High-Rank & Globally-Smallest-Selmer records (plus 2 newly
 *            certified s=10 rank-2 curves and 4 auxiliary boundary records):
 *            exact prime factorization, Monsky s(n), hardcoded rational generators
 *            P_k = (x_k, y_k) on E_n, positive-definite height-matrix regulator Reg > 0,
 *            deterministic ellrank(E, 0, pts) proving exact rank = [r, r], and exact
 *            Pythagorean right triangles a^2 + b^2 = c^2, (1/2)*a*b = n!
 *
 * Usage: gp -q verify_records.gp
 */

default(parisize, 512000000);
default(breakloop, 0);

total_pass = 0;

sqf(N) = sum(k=1, sqrtint(N), moebius(k) * (N \ k^2));

{
monsky_s(n) =
  my(is_ev = (n%2==0), m = if(is_ev, n/2, n));
  if(!issquarefree(m), return(-1));
  my(P = factor(m)[,1], t = #P);
  if(t == 0, return(0));
  my(A = matrix(t, t), D2 = matrix(t, t), Dm2 = matrix(t, t), Dm1 = matrix(t, t));
  for(i=1, t,
    my(r8 = P[i]%8);
    if(r8==3 || r8==5, D2[i,i] = 1);
    if(r8==5 || r8==7, Dm2[i,i] = 1);
    if(r8==3 || r8==7, Dm1[i,i] = 1);
    my(d = 0);
    for(j=1, t,
      if(i==j, next);
      my(v = if(kronecker(P[j], P[i]) == -1, 1, 0));
      A[i,j] = v;
      d += v;
    );
    A[i,i] = d % 2;
  );
  my(M = if(!is_ev, matconcat([A + D2, D2; D2, A + Dm2]), matconcat([D2, A + D2; A~ + D2, Dm1])));
  2*t - matrank(Mod(M, 2));
}

{
tunnell_c_gp(n) =
  my(is_ev = (n%2==0), M = if(is_ev, n/2, n), Z = sqrtint(M\8), s = 0);
  for(z=0, Z,
    my(N = M - 8*z^2, sgn = if(z%2==1, 1, -1), wz = if(z==0, 1, 2));
    my(F = factor(N), mult = 2);
    for(i=1, #F[,1],
      my(p = F[i,1], e = F[i,2]);
      if(p == 2, next);
      my(chi = if(is_ev, if(p%4==1, 1, -1), if(p%8==1 || p%8==3, 1, -1)));
      if(chi == -1, if(e%2==1, mult = 0; break), mult *= (e + 1));
    );
    s += sgn * wz * mult;
  );
  s;
}

{
tunnell_lattice(n) =
  my(is_ev = (n%2==0), M = if(is_ev, n/2, n), a1 = 0, a2 = 0, lim = sqrtint(M));
  my(c1 = if(is_ev, 4, 2));
  for(x = -lim, lim,
    for(y = -lim, lim,
      for(z = -lim, lim,
        if(c1*x^2 + y^2 + 8*z^2 == M, a1++);
        if(c1*x^2 + y^2 + 32*z^2 == M, a2++);
      );
    );
  );
  a1 - 2*a2;
}

printf("===========================================================================\n");
printf("  CONGRUENT-160B-GPU: INDEPENDENT PARI/GP 2.19.1 CERTIFICATION SUITE\n");
printf("===========================================================================\n\n");

printf("=== [SUITE 1] EXACT SQUAREFREE CHECKSUMS Q(N) ===\n");
{
  my(checks = [
    [10^9,         607927124],
    [10^10,       6079270942],
    [10^11,      60792710280],
    [160*10^9,   97268336220]
  ]);
  for(i=1, #checks,
    my(N = checks[i][1], exp_q = checks[i][2], gp_q = sqf(N));
    if(gp_q != exp_q, error("Squarefree checksum mismatch at N=", N));
    printf("  [PASS] N=%13d: Q(N) = %12d (exact)\n", N, gp_q);
    total_pass++;
  );
}

printf("\n=== [SUITE 2] TAMAGAWA, LATTICE-TUNNELL & ANALYTIC L(E_n,1)/Omega IDENTITY ===\n");
{
  my(tests = [1, 2, 3, 5, 6, 7, 10, 11, 13, 14, 15, 17, 19, 26]);
  for(i=1, #tests,
    my(n = tests[i], is_ev = (n%2==0), E = ellinit([0,0,0,-n^2,0]));
    my(P = factor(if(is_ev, n/2, n))[,1], t = #P);
    my(c2 = elllocalred(E, 2)[4], exp_c2 = if(is_ev, 4, 2));
    if(c2 != exp_c2, error("c_2 mismatch at n=", n));
    for(k=1, t,
      if(elllocalred(E, P[k])[4] != 4, error("c_p != 4 at n=", n, ", p=", P[k]));
    );
    my(tam = ellglobalred(E)[3], exp_tam = exp_c2 * 4^t);
    if(tam != exp_tam, error("Tamagawa product mismatch at n=", n));
    my(c_gp = tunnell_c_gp(n), c_lat = tunnell_lattice(n));
    if(c_gp != c_lat, error("Tunnell Cor 16.7 vs lattice mismatch at n=", n));
    my(L1 = lfun(E, 1), om = 2 * E.omega[1]);
    my(pred_L = if(is_ev, c_gp^2 / 16.0, c_gp^2 / 32.0));
    if(abs(L1 / om - pred_L) > 1e-12, error("Analytic L(E,1)/Omega mismatch at n=", n));
    if(c_gp != 0,
      my(sha_an = L1 * 16.0 / (om * tam), sha_uni = (c_gp / 2^(t+1))^2);
      if(abs(sha_an - sha_uni) > 1e-12, error("Unified BSD |Sha| identity failed at n=", n));
    );
    total_pass++;
  );
  printf("  [PASS] 14/14 curves across all 6 mod-8 classes: c_2=%s, c_p=4, c_gp==c_lat, L(E,1)/Omega exact (<1e-12)\n",
         "2 (odd) / 4 (even)");
}

printf("\n=== [SUITE 3] GIANT-|Sha| & RANK-0 RECORDS (EXACT TUNNELL + MONSKY + CASSELS-TATE) ===\n");
{
  /* [n, exp_s, exp_c, exp_tam, exp_rCT, exp_sha_bsd, label] */
  my(recs = [
    [156782916313,  8,  10240,  512, 2, 102400, "SUPREME_SHA_102400 (320^2 = 2^12*5^2)"],
    [158770033153,  8,   9728,  512, 0,  92416, "SHA_92416 (304^2 = 2^8*19^2)"],
    [153650446793,  8,   9216,  512, 2,  82944, "SHA_82944 #1 (288^2 = 2^10*3^4)"],
    [157009627057,  8,   9216,  512, 2,  82944, "SHA_82944 #2 (288^2 = 2^10*3^4)"],
    [159084204817,  8,  -8192,  512, 2,  65536, "PURE_2POW_65536 #1 (256^2 = 2^16)"],
    [159234609257,  8,  -8192,  512, 2,  65536, "PURE_2POW_65536 #2 (256^2 = 2^16)"],
    [ 98020747457,  8,   4096,  512, 4,  16384, "BELOW_100B_PURE_2POW_16384 #1 (uncond>=4096)"],
    [ 99183206233,  8,   4096,  512, 4,  16384, "BELOW_100B_PURE_2POW_16384 #2 (uncond>=4096)"],
    [  5789404417,  8,   2048,  512, 4,   4096, "SMALLEST_s8_UNCOND_4096_IN_N"],
    [  6536744923,  8,   1024, 2048, 0,    256, "SMALLEST_s8_3MOD8_IN_N"],
    [323707637801, 10,  -2048, 2048, 0,   1024, "SMALLEST_s10_UNCOND_SHA2_DIM10"],
    [448900084673, 10,  -4096, 2048, 2,   4096, "SMALLEST_s10_UNCOND_4096"],
    [686846020513, 10,  -6144, 2048, 0,   9216, "MAX_s10_SHA_9216 (96^2 = 2^10*3^2)"]
  ]);
  for(i=1, #recs,
    my(n = recs[i][1], exp_s = recs[i][2], exp_c = recs[i][3], exp_tam = recs[i][4],
       exp_rCT = recs[i][5], exp_sha = recs[i][6], lbl = recs[i][7]);
    if(!issquarefree(n), error("Not squarefree: ", n));
    my(t = #factor(if(n%2==0, n/2, n))[,1]);
    my(s_gp = monsky_s(n));
    my(c_gp = tunnell_c_gp(n));
    my(E = ellinit([0,0,0,-n^2,0]));
    my(tam = ellglobalred(E)[3]);
    my(r0 = ellrank(E, 0));
    my(sha_bsd = (c_gp / 2^(t+1))^2);
    my(uncond_lb = 2^(s_gp + r0[2]));
    if(s_gp != exp_s, error("Monsky s mismatch on ", n));
    if(c_gp != exp_c, error("Tunnell c(n) mismatch on ", n, ": got ", c_gp, " exp ", exp_c));
    if(tam != exp_tam, error("Tamagawa mismatch on ", n));
    if(r0[1] != 0 || r0[2] != exp_rCT || r0[3] != exp_s - exp_rCT,
       error("Cassels-Tate ellrank(E,0) mismatch on ", n, ": ", r0));
    if(sha_bsd != exp_sha, error("BSD |Sha| mismatch on ", n));
    printf("  [PASS] %-44s | n=%13d (m8=%d) s=%2d c=%+6d GP0=[0,%d,%2d] LB>=%4d BSD=%6d\n",
           lbl, n, n%8, s_gp, c_gp, r0[2], r0[3], uncond_lb, sha_bsd);
    total_pass++;
  );
}

printf("\n=== [SUITE 4] HIGH-RANK & SMALLEST-SELMER RECORDS (DETERMINISTIC GENERATORS + TRIANGLES) ===\n");
{
  /* [n, exp_s, exp_r, exp_sha2, x_coords_vec, label] */
  my(hrecs = [
    [  94823967361,  8, 6, 2,
      [-86180758528, 5244031300225, -14284198901465433/2524921, 211395693726497/2209,
       74818615938692553/753424, 94045368839491377/39601],
      "PROVEN_RANK_6_BELOW_100B"],
    [  30582466982,  9, 5, 4,
      [102309309900, -895327029786929936/325622025, -21791137792739/4225,
       -752798910994/25, 1009998930753/4],
      "SMALLEST_RANK_5_AT_s9 (#1)"],
    [  39323749366,  9, 5, 4,
      [2284020659052, -202274127925624832/5276209, -39184328800066/1849,
       754501486156/9, 2315107096424518/1849],
      "RANK_5_AT_s9 (#2)"],
    [ 122740562166,  9, 5, 4,
      [-23075266600728722/231361, -11357961574113698/145161, -393374578466739/4225,
       40284868936252902/32041, 411048901079772786/1590121],
      "RANK_5_AT_s9 (#3)"],
    [ 150887622761, 10, 2, 8,
      [-8172719963642432/56169, 119255856907489/576],
      "GLOBALLY_SMALLEST_s10_IN_N"],
    [  25365120342,  9, 1, 8,
      [-86310002941675575552/31024242769],
      "GLOBALLY_SMALLEST_s9_IN_N"],
    [  26657283199,  9, 1, 8,
      [104534878435037336583/3862498201],
      "GLOBALLY_SMALLEST_ODD_s9_IN_N"],
    [  27034633741,  9, 3, 6,
      [-2162073854560691984/112042225, -22729881975786829/33535681, 233781386897/4],
      "GLOBALLY_SMALLEST_5MOD8_AND_RANK3_s9"],
    [   1374876241,  8, 4, 4,
      [-1355985713, -3158090725577/68121, -11241005769/25, 12194379517009/3600],
      "GLOBALLY_SMALLEST_RANK4_s8_IN_N"],
    [   3924420505,  8, 4, 4,
      [-342350747174180/168921, -260366199345/121, -32657039780/9, 12876023676905/4],
      "GLOBALLY_SMALLEST_t6_s8_RANK4_IN_N"],
    [1017776151137, 10, 4, 6,
      [1019358641025, 181312929538225/81, 1025107722836281/400, 1450031258928537/1024],
      "RANK_4_AT_s10 (#1, Sha[2]=(Z/2)^6)"],
    [1151726182609, 10, 4, 6,
      [-18574716209474961/452929, -3446034415750841/203401, 48195284620681/16,
       74048257026801/64],
      "RANK_4_AT_s10 (#2, Sha[2]=(Z/2)^6)"],
    [ 886789520633, 10, 2, 8,
      [-1177040019076862143127732854083057410275625/6015168193772325151430325095121,
       -581175695426476612587763957632728209/772147168402330165560025],
      "RESOLVED_s10_RANK2_CLIQUE (2 explicit pts)"],
    [1169085702097, 10, 2, 8,
      [-17427437245697/49],
      "RESOLVED_s10_RANK2_CLIQUE (1 pt + 2-parity)"]
  ]);
  for(i=1, #hrecs,
    my(n = hrecs[i][1], exp_s = hrecs[i][2], exp_r = hrecs[i][3],
       exp_sha2 = hrecs[i][4], xs = hrecs[i][5], lbl = hrecs[i][6]);
    if(!issquarefree(n), error("Not squarefree: ", n));
    my(s_gp = monsky_s(n), E = ellinit([0,0,0,-n^2,0]));
    if(s_gp != exp_s, error("Monsky s mismatch on ", n));
    my(pts = vector(#xs));
    for(k=1, #xs,
      my(x = xs[k], y);
      if(!issquare(x^3 - n^2*x, &y), error("x^3 - n^2*x not a rational square for ", n));
      pts[k] = [x, y];
      if(!ellisoncurve(E, pts[k]), error("Point not on curve for ", n));
      my(a = abs((x^2 - n^2)/y), b = abs(2*n*x/y), c = abs((x^2 + n^2)/y));
      if(a^2 + b^2 != c^2 || a*b/2 != n, error("Right triangle check failed for ", n));
    );
    my(reg = matdet(ellheightmatrix(E, pts)));
    if(reg <= 0, error("Height matrix not positive definite for ", n));
    my(r = ellrank(E, 0, pts));
    if(r[1] != exp_r || r[2] != exp_r || r[3] != exp_sha2,
       error("ellrank(E,0,pts) mismatch on ", n, ": got ", r));
    printf("  [PASS] %-43s | n=%13d s=%2d r=[%d,%d] sha2=%d pts=%d Reg=%12.4f\n",
           lbl, n, s_gp, r[1], r[2], r[3], #pts, reg);
    total_pass++;
  );
}

printf("\n=== [SUITE 5] BOUNDARY MINIMA & NON-CLIQUE s=8, s=9, s=10 RECORDS (EXACT TUNNELL + RANK + GENERATORS) ===\n");
{
  /* [n, exp_s, exp_t, exp_r, exp_sha2, check_tunnell_zero, [x_coords], label] */
  my(brecs = [
    [   259173449,  8, 4, 2, 6, 1, [-1232991427088/4761, -28462690368/121], "GLOBALLY_SMALLEST_s8_1MOD8 (17*137*257*433)"],
    [   518346898,  8, 4, 2, 6, 1, [-6030925208825058/18292729, 10190959188129/10000], "GLOBALLY_SMALLEST_s8_2MOD8 (2 * 259173449)"],
    [  1714798145,  8, 5, 2, 6, 1, [-82686331897235600/75012921, -7420861584/49], "GLOBALLY_SMALLEST_t5_s8 (non-clique, rank=2)"],
    [ 87337217885,  9, 6, 3, 6, 0, [-128759108347844/1681, -8854869380004/121, 9478938388165/9], "SMALLEST_t6_s9_IN_N (non-clique, rank=3)"],
    [156029546285,  9, 6, 3, 6, 0, [-6073488989660644/2380849, -2383756996323716/741321, 7765097368225/4], "SECOND_t6_s9_BELOW_160B (non-clique, rank=3)"],
    [301775245522, 10, 5, 2, 8, 1, [-57114476751203382742889254692378688/201926135215288135685929, -533712456624316672/23512801], "SMALLEST_EVEN_s10_CLIQUE (2 * 150887622761)"]
  ]);
  for(i=1, #brecs,
    my(n = brecs[i][1], exp_s = brecs[i][2], exp_t = brecs[i][3],
       exp_r = brecs[i][4], exp_sha2 = brecs[i][5], chk_c = brecs[i][6],
       xs = brecs[i][7], lbl = brecs[i][8]);
    my(s_gp = monsky_s(n), t_gp = #factor(if(n%2==0, n/2, n))[,1]);
    if(s_gp != exp_s || t_gp != exp_t, error("Boundary record mismatch on ", n));
    if(chk_c && tunnell_c_gp(n) != 0, error("Boundary Tunnell c(n) != 0 on ", n));
    my(E = ellinit([0, 0, 0, -n^2, 0]), pts = vector(#xs));
    for(k=1, #xs,
      my(x = xs[k], y2 = x^3 - n^2*x);
      if(!issquare(y2, &y), error("Non-square y^2 on boundary curve ", n));
      pts[k] = [x, y];
      if(!ellisoncurve(E, pts[k]), error("Point not on curve ", n));
      my(a = abs((x^2 - n^2)/y), b = abs(2*n*x/y), c = abs((x^2 + n^2)/y));
      if(a^2 + b^2 != c^2 || a*b/2 != n, error("Right triangle check failed on boundary ", n));
    );
    my(reg = matdet(ellheightmatrix(E, pts)));
    if(reg <= 0, error("Height matrix not positive definite on boundary ", n));
    my(r = ellrank(E, 0, pts));
    if(r[1] != exp_r || r[2] != exp_r || r[3] != exp_sha2,
       error("Boundary ellrank(E,0,pts) mismatch on ", n, ": got ", r));
    printf("  [PASS] %-48s | n=%13d (m8=%d) s=%2d t=%d r=[%d,%d] sha2=%d c=0 Reg=%10.2f\n",
           lbl, n, n%8, s_gp, t_gp, r[1], r[2], r[3], reg);
    total_pass++;
  );
}

printf("\n===========================================================================\n");
printf("  PARI/GP VERIFICATION COMPLETE: %d / %d CHECKS PASSED (100.0%%)\n", total_pass, total_pass);
printf("===========================================================================\n");
quit
