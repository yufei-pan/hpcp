#!/usr/bin/env python3
# /// script
# requires-python = ">=3.6"
# dependencies = [
#     "xxhash; python_version >= '3.7'",
# ]
# ///
# No multiCMD: hpcp carries its own copy and runs it wherever an installed one is older, missing or does not import (setup.py).
# A Ctrl-C while Python imports this module: Python's own handler can raise it inside importlib's weak-reference callbacks,
# which drop it, and the run went on (a move to its removal). SIGINT is held in the importing thread for every import of
# the module (_signal: a builtin, loaded before any module runs), and the finally lets it in on every path, a failed import
# too, only where it was not blocked before (a forkserver or spawn pool worker imports hpcp with it blocked, until
# _init_worker). One that came meanwhile is raised there, at the finally. Below the header the module imports nothing more
# and runs no subprocess (_fat_ioctl_numbers).
import _signal
_IMPORT_MASK = _signal.pthread_sigmask(_signal.SIG_BLOCK, (_signal.SIGINT,)) if hasattr(_signal, 'pthread_sigmask') else None
try:
	import os
	import sys
	# Run as a file (python3 /tmp/hpcp.py), Python looks every module up beside that file first, in a directory others may write.
	# hpcp is one file: it takes none from there, a multiCMD.py neither (it runs its own copy).
	if __name__ == '__main__' and __spec__ is None and sys.path and sys.path[0] == os.path.dirname(os.path.realpath(__file__)):
		del sys.path[0]
	import argparse
	import array
	import concurrent.futures
	import concurrent.futures.process
	import contextlib
	import errno
	import fnmatch
	import functools
	import glob
	import hashlib
	import io
	import itertools
	import locale
	import math
	import multiprocessing
	import multiprocessing.connection
	import multiprocessing.queues
	import multiprocessing.util
	import numbers
	import pathlib
	import platform
	import queue
	import random
	import re
	import shutil
	import signal
	import stat
	import struct
	import tempfile
	import threading
	import time
	import unicodedata
	import uuid
	import weakref
	from collections import Counter, deque, namedtuple
	from concurrent.futures import ProcessPoolExecutor
	from concurrent.futures.process import BrokenProcessPool
	from math import log
	from pprint import pformat
	try:
		import multiCMD  # type: ignore
		if tuple(int(x) for x in multiCMD.version.split('.')) < (1, 85):
			raise ImportError('multiCMD too old')
	except Exception:
		import sys,types,base64,zlib   # noqa: E401
		multiCMD = types.ModuleType("multiCMD")
		sys.modules["multiCMD"] = multiCMD
		_SRC_B85=r'''
	GhUEUl[%;VZ68pHI"hM$X1B4"#h#MR[f[POj-!DBg9N#c-23DY_4aCr_O)P#"DM!jCVIL,c9=PohDa+(fU%tSP)W]&!0FLe]6B:I9*>lQNJrgTN/YprN
	ukK_jl;8Hp,JPTpD16=X82*R,JRR/QRa^p>qNDA3#XD&(W0gH7Di.!+^[[5q/i'b<r%,Df[&sD`@/lpbLo##iW#rp\XLjB7<C[t>t+?R[N)I4b@k3Mb:
	G+u//8n$e*I27?*Eg5<90CP+oJErn6r`KB9uK#^/urLUT>l<ijOZQ5PSZP?Y@c$3?2TH_pQ*9A3%Eu((2Osntbl8aa=CH2q$0]kASX@doXlqR/[*\d91
	Lu>\B%Di^&:cpXuj&Y,D)314L3)M7R&J_qCD@/Z-E#<mc[$/6Beb^:F[LBg,aNnADc@ZWc5*$;@5Fm34',o%P3]@B_Q3HuV.bV+&"`\%@+AfZ?=9ZGjs
	JU`X7cWhF_g?(B/@hRmN_k-G?o,4H+<e";ZXVD"!Z3(SOCpu_54jOb!6Na4t],A]^c$(e=#Jf!`QG.:cYe5&j8pNOO>RZkU50eA3:5ToU/mI.d_)el<;
	Os]bL3&l3VlKBdInbh`-nb5-BhmBulXaS@)>gI"9*J,\.Ed-D3s6#T@@iEM9c]<QJlCe&.d<FPs=daehr+(m73"):U'/n8\hE4$tjmXgLo7pkE!ALYmq
	(rKWoCIFXs0qUk_4V[_?Pmn]r8h^-m-Uj,dAB(P0Cr2kPdb'Ub4B_DXT0RRadaEcpd9'\MK9<j367jlR*WE][_>3^blV0\#QoC"I!Bu,r:T$,o\efla`
	4jU_=p_IS\r2rL9@&\I;tFaIX_!3_FWLs\]RDr5K.q2LX0m7%o^]8r&C2^=X-'j9jaN_*rR75fq&YVZR#&Wo-427Yl4AXI!]pTE-M_Rs5rD0lO#&4&Zi
	PtrkmdRV8%BV-LoPdDdT(V*P?\a8PmTG.[hFXiU@uC<@\/ULf1Y9DMrS7D!B2,!(#P8*rYa-kk1VkiR8lt4T,qdqt]T+"Y8_M=:>54!`a=X`q%dETAVJ
	/Q#`gHg/)#Mil@DEq2F$G(YNPCR?%H?lgrek7L+V/rV6k*)YWn+(&YJCRT?g]"4EE6n'UZ.paEBd3r8*Ngbh$?9t/DL.W*#cN3CjNigj?hOPtt]-O7CS
	jn_<B@?_2t:Bp!gpW;rQQH;D'K1CdUidp#sa5?L=qdc4X<WRgS88l54ch\HSq>54!J!gi$`F>:>JdXg5UMbn_lK(!*bMheC$\74?fLQk-&7kJ6P200j4
	1C/f/llJTe*WVN&F%!F?;FW_Zl)65Lt/_-1/IagSH20u-GNfWT?mEg7puoY^hk4XmXG=UNjFT:+dcpgH10jKLZ=G,E$)C5qd:$;B]9'cd7Va7LZlENFf
	DB-==pl0H9(R"@0!^n,Q+Fjo5XKYcFj$k#Q?"U4Q/ZJ!^Id>PM0^7S^5ej5aVGi4p#g?IgAO!_o/)`cQ8F>6$_pILq!_sJrAH_;G3GOF5/^e0eK<Zjt^
	-l"'FD6\-6]%@<36#>I_'mi:@3Y'd.Ihh?d!oG[+e[In0eo(5*82&K&S8d&3r^%2YESL4U@nm&T@k-Y!ZjpY.mH:Qf^=KIr3m0Orcf*r@+i4)VoVF2V4
	&$i9W_KFlG1H5Fs-#^ne+YC<"FB4D-$]KLb,04@5?05mu;`@^;qS9VrgbMm*=`-r?/QGX^=6LU2^KDe>8s"`Vf0Z$tmWt[(bi-0]UBGPp")A?A84F6oJ
	jb'YZS4f^uJl]amkp+o;Wa`gADm?U\aCg$eZV_KK;5N.O?sY(iNV)T(O"$0Jj6&'kP<2,mcH_H1,Q%/pm6-Uo[4t3B!RlSC:\4<`MYn$(Zt"V*m_8=61
	L,pBeB@/6A0g"O+21Pj%<``+o'9rrZf@SWD$(OV='Z.P9"mpH!;Ni+n9!:6^]oKI^:!&SOl%3+nleAE-)B]l!;h/W9)8Yg$@pX09N7SLo*'>/]`UK_,%
	kP"!i.CqV9o*>$8!j&0e7O4!u1@AA7N7"FKrE"hJ$l`'Hu,oo`H=I3>'Y!SH+EYKT\)q&Q#$eeh\4RJ"WJB/;HJJN,S<(3qeY8%0Bn0ksmXj_^P!`AEB
	:P^s<F!q8=qL$j/<-n.LJU(J'."08'[-G'A-B!<P-lGJZ$=:5A84L,IM*V%,Xl_KVF@L0K4NNP?\V<52obkrYQSS]1r61PEKA^;F\:G?r`d4",N.Oo?l
	4$TMUsDRgn@jHedC9!M3]'(,BIP980T@L`*iC^J<gWKQI.DBm6rml8ki\V`[>hr-*R'DRADGGauZ]0n;GC6Emrh]O.m`a&S4IG-=tlan^`A=:!@8;F_;
	CBhY6aY*#/_8Ue;ldAesN7Yl,!ZNR'F2pph:iB1OWS8q#n*f$R-u=*$j_C'\':O!XGf;L@+,%L71:.,TKJVM524W)m2"7CraYYYO!BmG?aa*^N1umP7j
	q%_fl0c8Y8Nf&`AOY%>lq6^RD__HA55'T?;D%Y"I,`sZWV\C+Klt+^HTchrmG?o7"Ftf^afah"QQmm^l.4S!+*`"oT@`[7QHE[3Z'^fcgI"#gf[MOm)C
	_.F,5<!bC,>BicYqgTC)Zm3"WTqN!PVrm@LY:.KP_01i">n\J"GgZb#6k+A%Wjojb8K1>>C#+TL9R^6^d*/?oX\Y$t0$/kGnXoP<L[`b<.<5>Z#%`p_Q
	010-WRW+H@"AoDcJK1]/7HDt/2]:[92l1@Ea;#uh[;<=r7G8Mq)[&kNh#<$3-KoH^\1(ZXl.lV,]LW&'#)j97&0kV";k3sknKD2hanjHgOZq1S`fK(L=
	N?VZi'-1\*k#Q;gq6k<XHL(@noHb]m6Bi##Cbbj't^nKEI/sfPpW$%bM2/HVJ%1/:B6BI'h)1hpoE!V_$1l^HT^tj47lS,QD.>l5J:RU]di._[ZVP/_g
	DS]tt8`9[,XChfc+t5(l&0-(K%G'Hr5\`%p?95\W9ro*b[9l7AHFLq5mGS=_FK*Y5Q+i3>k>DGp:fQ9pf@ZDU.JgY#B%.?]L>Ff9Mtt>A#,EN+.PU.BE
	-Hn+L2^N.r/4cD_@e$-(OoqqV\YN$d@4RY&t1<&MN\WHkAZ"U'%?8HDoOJM,$@;UO^N4l'$5gFp@TD;F?[l<6.hE,:r1Bk:edBo4YT2-36*Q_BoJ&rdZ
	@]'23K-.'WE(SEbgR#@?jWP:@'18"Ys`-&@rGh#r_iUD.+\/A8rS^ijt-Ai;)p5aVcHQ2R5cTZ>4U@@?b&0'3r_u,%X>\MFXfLJLg:\5S2mPksuW^aiC
	P@fGtE6rlQ/\)T"4VQJHekf+.n*8/W2if*qB6X#7+`2mZdm0"f`sZh,`:,+08#m2.4>[kkFP%#UZ3Va*\IJ6>r<!,V9;c0$U[7r9cdVl3UVc*[;6,--d
	j%a'cJg?P$?*hf5E3GdFFA]q:D=e%@S9AlFU4G;CT0g4jeh'p0)6@toFKSY4d^l*T!OuK<FT%%4XB\8i;Lc7%qRZE"^#N6nc:gCmm9X6oR.>(t)dX/,1
	&T&2AoW3n,GR@G`U])CQ,6^d_ItE=:$E)g.\-Q(&(]aVFPh8/Jj$X%I2T+:hM?o6Qe9[V*KTRFi(n_-r<u%2+eoIJ78N=tFit_d@q5)u2_\)6e#08bZ"
	Y9LYD^]r&"MZ!eNHs"k0u-`ipG#C,W$8$2ApYaZW8[jJ72;Q]E6DASO^/U=W2c[d57GI-G>hZnif8h,6G?Y59s_r62mS#$%R1)em0"5lJ0WU*WST7.MG
	H*O*)`Q7c#YY,$-AW$r%MAf9G:Z#1$,5@Hs_a=)`^3_)h)I3@5<AeJ!c*A=tcjqC<(6n5!p5J"1;Ph]MBgf)jdt3p!_KnD"tfQiaSb'.7:3i(i+B4Sf-
	Fh>W`hoq(se]r?j6;VkgJZM<>)Mk'_,,]9V6rV%Zm(LG1_$cfD'e-7d-qf\Yt=*"G;Yn_k\2jo`8(HjB:g"H7rRN3K\s2O'Zn;K.e'g]jJ,$Q_A,;</E
	7/Di:Cj3\h`Jf.,oG2sm!<H17Q+.<N3ap6:V0YmNsaU@kmY(!0l,1PW?0BNY]7*l?W;";*N)5PL$kUIOb;fqJ,k6Lm#a\ns,i?(C%+G:_(qG:aoHsiML
	2M@?1mNR:lJ`KZol'\_hd#5P=9S^)]:'i2aWBV*4+aH)\).#umq\V'K;`[9sq0J@*9liDNBK@eO8L5WAdR4]fg#>n;p_)mLQ]BWI,:IR+5g8Q9!Y4LX"
	".C]0aZ!pcfI\^=No&R!?0!+)\rd<0OA[$f$Lg0$-,anPclQB;?p,EH'Cf%qpZI3&U*7fCfp:KG"CU-4q=UIP=/\MEWqT/55:)ko;,6l`."o<6CY8mJL
	V9-W,YW6rW"JLGt+2DWnSJXLQ<l^eRZ6DXt7#]mV[olCK]H<]n5>,$(B,$2N9N*cA6<g@S-h6!-0KpKnE)H,ahtPIPSX-YpKRHDd[DnOV!kWQ:9rPAG=
	Ba*aOhT1QOQ`q"b'>^Q1N\JlL*$c./m"G>u\4(rK6&4;MSg>`Y4m3)-VZ*-b+YWcL;N:qmlgem]=mo6iJMPZesKK0oX___QcO&cFqQA;]<p[8a1W_OW^
	+Mm.:K7,:%G!#4@E29A'N[":#V6Ik&r(CGGV/3'@6>)i5B`/b:*d%K\)OqS$[0+^Y(J3$HMo'@_qLDHi;F0k0NU(^Jml7h@m0E!5A]La,^@`;(:e:_`^
	\ek<PI(DhGq+,S>aTo[WoB.pD1A[5MSSb<j0t]mYD91:*6V#iS;oq*?[Am?"l`;LhQPN/lcKd]/_PXgRqAR8BhD;;:5^F7<nSM`GV[e)F((4E@9697(@
	4sr.,$20sSJXCA^daeqB9PN.hWCQ/8ulZ<fYc.ICMT/tYZ%K;5\S)P9T9kq(%"+MA*fBa$03'D97$AgUGMd4==*!(JSN#B=A3@DnZUSR'hTV\b:IU(G*
	n;8j%g?o&-rMNO]Y%%9-forGOWLjr[s\Rc5.Z33ge6*/5(GU_.57IY3.W]^ug(^5sTS`rH".K:]'YFpik%kdT<bcJU(L2JX6&?W?U+p>QASam8I]\a.j
	_P;#Ocgl4[boDPN**C`\75TgDD$5"0\>iL84SLX0<I^.J@RgS6R2e$=_#s8(g<bJQ8Wr2:9XXS___gXl3paaA[&OeF57)8]$\*iXaLq/ko&drlH?$L*q
	3i^.K5"0<H<!@h=U(CS\s"-LYGO-ZP>3IO-m$qUKgSPCZ1_MtfGR&oEm(5ShhV,7=05-9Pi9-00XnYK3H7bN-5/TA=A)duQb6G4Ehhf%mja/,pc%LSOd
	.YO<F$AY?2PDSOq>`u':EdW)IaE:2JCO!B2IRpTY"8'r48Wq2;%]JaWZ\bkilBKo"<?e.=`'RV+GT]D"l6V<8@_2Y?WNs./LY_LUXuu*W`'`dt[e&03q
	r!e%K?!NBFuDDZOMRLj>\Tbq_X9Z*Dmb=X.lb$am<2\UUcWt+7<>0j[Y02TrEOV#Y-R:kV:49H0;J>bc:U]ker#9JU-n#,4[bUUK@pRt?<Y[4T9N*g4@
	$AcR`qR>:4$St#*Vh_>!N8\_Nl5[`,[b92c!=T5P;*n@BFJ=lS%B;Re0[P]b%"3=)p!"q+"2%"C:jSGlYkR?OoEE^eNm?$jcq]_C=QZ+!ClZB%NE>K\)
	?W9?de(<KDS3gY2Q0[]3JBMn@N`H*kJTeC>[-Np;e\R;=@I;VZl"A3o*\c/.93$:'1_dT?)_W!C<#CcO\s_U$fdk$(q31.nV3n%,F'[$0hJEb'=UZlPO
	GrpADqcAK'8>?"b,Pl&NQ%Ai9_hVjsf:nKbeh*f?'\:&#dLM;A!G;d0&3[=Hk6$Pq!G^a:84esm6h\if9&%Cf['WYCS_8]X'=jig:3Dmq$c>"Vc.W7mc
	`J$dPbTCD>JX2P[Mj)8GkrC.(dJAu7,gqiCLYPliRJZnD&4%2!=jJ-=<?k"D:(nD.@Fus+368rX,R&J5>%Am<)o6jPg*OCHB]mrm%.IOO2./IP_b'tdR
	/Gb.%,h/m+ie\TP'$%7MWTO&550;o7a`DT%]Rf+]WODjp@VG#dMXg>H9JP622lgbQ,]:m;\WDu;99IZ9[p<]o;QP*=aU8>I92#e'T+KP!T/)aJ"Ps4e8
	iPiA6ou#WB3eMePi84Uo\WJQ%7!H8Y(HXN\HSkrcN'+XPdX+(I"b_@;C*L#:Vs$9ghs3W`i-0l0>q;%=>NWH3Z0W&*4CT18/H/;J+,i.9[sLe!E)!R#/
	PRf3kh*"q7i:7\f7,.i%C<.2(;$)UR]*ipE]2%V`tKK(%?9/50>qP!`Ml,6^dtf`G%Q$*h5J')JA:1;C%g&j7_`,QgB0%)ekL]lOd*&\?Ds09)Vd$reP
	MgSpPVH!75X@pMB"eT!DXdi&5YcW&es%U/]iGa1o(k4)2i7I%p6&esiW/VA86h=!h$21D^a<Yj,ASJmHX[a`66]p(.QSILBnh+c(aU(m&'8+!k6r&4-&
	p<J]e]XQmag/7C.G>W`Sh(eaPNfh%1X,)h\,#TV(Hh`N/8A?'!\N40&i.\B3Udoh)$1.WI]fq/PqX,3hb^^[V_VY3&`b`00ZjS'CM:0Me`XjBbd<.E]V
	)#6lq$BT4$=JB%?A*A*n0F%rV9PKK4p%hH@NZUb7@uX%40.c%gm-s9WDIl-Ok2_/ZpI]eRc4(JfR1t4P:(X#+q<9[eZ<Xg*AG1l%+((Fo=]Oh8QH83I'
	Zpnb+Xs6jjb):(caEP"BQS_*:Nkc*P\6W4dhnm=L_sl^I.nu#q;PKH[i<GVdioq7A/7fFZbP_P7\tE53u,Gc1seP;a!OFP8B<Cd^7eU,4%Fga/@!`>5\
	m&)%gTZBY@[1/\X+)7nL1F"IA3[k]nnT^6dH%r^NbmfMdZq3[;9?8=Y%PIUF0C&WXfL>.rAYD"<V!QbIGaR[T>0Ck0<VnoX51>un9D5G6EX;e.LbRetj
	o>-]Q0([jX^]Qpj<Z[#*<W5->7V*-<$K$?FC#X+s!)43i2\m[!G*Oq*>2]^J&=XmUd4o9TDg<1eeiT&(>i!sO#=O8aW$81?'1YCH7<[i-+LonhLQLC,^
	GA38sSeXokMsj^uA_30S?+9-(RAqaB6%#q@W[]"!gUl!%XIB?9ZF"JqpQP`G-,c!cQ(?CW3<,c@S+Zm1g$S\-1l+aZU1f1,/$`3%R;TRbO>Y'!Wp#7r,
	"kNBM1Fg]k[pbNkVd,I>#9F.:TPR$<gd'V6cnFJ-u]GhE=Ud4AkllJX@6\>eL\;\1K>T]k0outo(KI\8%B]i%G;b=V7o\#FXW:4Uo0dNb'&)IEXs9Z!7
	02/WKGkYQI8QS@1KBt85EA?;mc$DF,9RL)4gu!P*A_&8.(L(h:de(iXVM^Qcj)Y1f@\Nde0I`]D2&&K^,pN_*m6HUe/-60H+8\MHh]"!$Ff>Ka7tMUYR
	;!bGE^LB8OcG*S.(PojWllPcD0.!`m]\X"4S"X-M67fh8$eZg\Xnf%oXP`akHrX$t:=fm;,/[?7%DbW7ptS(NT^,-,]V7b8F9&Q:0a8PBci>=AZp,OZG
	oJ99gfSc80klP1-$,o;[g&[<&#"u?2u3m(+>V)<Gns*R57^n\=W`qFBcjem0a/tgU"K5I.0I3cXf2Vj@n;B2I7AcrsR)I(a*d9L$.>nV#0(Q0T2n,W2h
	nLd<@UmT^oWZi=G6(,OE8=L6JE.g6^cY*D-@]IB!Q0PZS)Qtk+A@9Jr&63%bT@'#C0@IEG>f.K?WX7\\m$+Zej7CqV.\CsWW3ch4ab1HpS<C9tN7pO>g
	!Go6*RohOLUYoTVHQbs,'+o=+fO@=C$F7/oNNDH[I]h^26E1XH7VGJ3DEG[o]?d`O'!_t+M$)5rUMd^W_+i8cl*aEQ'AA%KC$Kb)8-8M0nl_Bpd+[n2T
	dk5+]6$akrACIoBG1"l,J:l]jKWJYU-<ahi1jr6$.=s%9`>@cjj%[Z8WWtXR<$j<1L%UWS@1Q<C@6d\NC<8StMG7,0r`_KAp6PS[>6P25.eK>9V%N1Fp
	JqGh*HY.EWYD7.@;#g0mRY:MZQYE*pZo;L$813SiXmMgb8@OAs$AT=P-TNOJ''ThhB7O3ieSc0R,fp(Y8L&#WSP]Bm"SA>1a_X2:T3>"X*T_*YPhGdHm
	=4qq\4E\bakdWdf"h'TdOX,MYrA+549XL0r*Hr-4Lk'ROj,NhV!Et<Oi6G+.q'/n^7E?enFO/VEC\_kNs>on4X+RB"$I^d<5N>0<$/D0<DKDDfKK,e"l
	^d?$SP?_"Fh,LfCZnnS.4t*gP1A@d%6"HfWKnGBPWtt4AAM>?4_!Ec?.f7"&UhFno(KBh?&]O&>g1DeQ`DK>NA<TL`f\ppl2+.nS]V%TEpn%OrG&NI4P
	?iq8Sc8po8YeCL$h8k!^Dh'BIan<c:B3SF?pNpQZT,$d>?7Vp*9`S\P<heY#WZiP;'3(54a$0UG)gXtF0L38EC"WP0Q<rt%1gau6X[0>fSYK<k,9"sB\
	&Cf01_gL!_bMbq(K$HoO^K"j'l=?*B$R#B!j-S4QC@]%K+;7oDtmR[3ngP-.$oAFi::T-'.=ir]YdO1(OT!#Y.tfI$>B.B"(lL@*>)5E]FBE];pAV6ql
	Wb(^esk28Tl[VF,-m"p5<WaDsqld]=(f\R1%M8=mtS,TUqLbdaSG+Z'2$)*EjZ@C*#n94SR*E89/9@!f/KO4PV^@cBEL"l/?<C9XCo^3kBUQN$mEc&:&
	HgG[3"W4A!!Y64c$G%'O]daf[Ud>m?PhIY@a.;SN0A!!B,SQ*m?[;nd2>TX\QI'(eK7=FX#O7ap-!IqeO[(c-7424=$$k-r`@d8Nk1@2+U'KUZ"H-E(3
	5\M>09%6I*kN6f?J7*UqeuQ8ZlF.0]&sgjA6Or-Sc!":RL5KkGQ#,f[og(VQa$*+[IrW)P;r&)ZFF2*lk,Xcu8JHGo8LB%gUT=(S?,B.Z7_IphhgGCqP
	Ab94&]]Bc3gaGhA_`L%gmTb`W#?he@_VFFD&5Y&".3*>5c7@7FQ<1Q]Z1SN1p'\aX#+0E@G%2U;WsOVN_0be\u)"?lm0"&7=dqRotc#uPq=6Og41GK42
	54[ZSno[CGpuMa#kiEeO%YIc#2-QM*q(ld*R?i7KRk8M]#,Zd/NT(%t(;!7<W0,X!SX%o`,^+82sZRl;":WdVEfb9dXPQkls#2`^D^5$bI>*%YrQHW1*
	+DUit^-/C[\6=Xo]A4mQ9o^d2@)D:)WPcHp9(lkP%_F?r=!$&u4tI"$qp\JqmAL+J]0jLAPP`6hd.?>_?':V&*,?HQnk>,;;[PpH+Q%a+f4:XuqPl3#3
	HeXKmAZglL>BeF]*Z#j5c4sOF5Vhn;+"n88Hl6Bt=nQcr4_uT5;a>'X;(XHn(#qDc$Z_K(]lkqG)4-ck\8uL^NhI]VYUOc?6=V1\]@&PS<_:B41%B2'a
	MB-N:8$nUr>#9P[-&4([^9WtOi?;9*AC3MDV5q/^k?c!Ma\4;_7nGA"q;p-62RENt\3j=[<mptr8%YQNah]aDN%X`;&pc6L(OlWaY.aigs0B,hgY6YT^
	]*ZU]h<\:G/)bCJ1&h\:JC*#SoqgDmJb^EpF`#TmjRS?9&g''VeS_X_6n;/SbNi[N)\=0GE>OCJDoO:/aUG#OoA:Zo9if8/k3`mQFMd4c!ueqQ7VbY?Z
	[a3(]5d]"dAnagIXFBEs#0`[/iB@!I,f&.#_-BAN<&F<XoKe0WaL?TNuZ)-gaY3gnVq@;fe\e(DDXr<<B\]]ZL8BMJtQJ2ck@YL"8#<0%KQ)(gX*'Mm1
	Y+FIoSX>)#f!RfF1lZ78g,<24cM0P1V07&YbT/40LP::[I%>_p3S&=O:r'*ic/Nt45,bN\q63;&N:ih!eucc4\-72:\cYJsaDP*7GVluqM[jMQ&IcGtA
	j*F<*3LN,7@;jL1XZs\o3c$X-g-[4d?>q5YNV@JG<j35DmOYT@2UB=63de<7Tfc1OtE:@PMgO@d*2(_;VW7Cj$gc:=YX_nu")X5AuZh3>!oYoeR_4.4O
	B.%Um'n?#Da.nuVOh;[o$_Kk\$K.,76U(E`ARrjVMp<4UB@$4,<>`gE-n6+o),G$&BN(p8!:=;Ws%>9!Xpk,T#ful+$J<L4J]7mBhH=,1BF8?3[B6bK@
	)o_8f2a6IEaVPsC['Gj@#M1)L%Bo/pf_29kmA>0V<Hc^XE97Blk\>k-6;1jJ?3D-l=3s$E[$m=NDO9s;El6RnQVVX%\O/NR_E)pReC14e3Fbj$g^MO^"
	%H/=?+/C]qX^WLp!0`P`+MF/3rCJOk>`$jOpu4JWZ"X2pektN,l1[2'<.G(bncXpsH\j0!iL8%d5mfd8LH,=%#\S.Ub_rJp`HS!HePZ_L?^eH;UVeh,U
	t4Ed2sI@4.<6?2I!&6.tOc>j5^q8j[9IA1B512aC=EZUX\_Z2*0e3jA,k\,X@n:GQBlOk9F.Q%>'#\lK+i>NaW56@Op.o*Y-;Y&-E_4/u[c,b0BI>iF+
	\oX,]d?P`X-V6qCV+nm@bS3o(j?6$Oo4(VYBgo:u?O0fdSeS)<>m=T@7*OA%g2cT+>q"."f9I`TeULf9K3qm$#<bo"'Y#$0^-#&JkI7U7Ec(t5\@AfN\
	"<7/QD#H54(;#e0O%!u,fX5$t't]'Qn>+&+GSmJaB)C1Xec/Ig@s(S9WF2m9=%ZNH"[_LV!iJL.\pnHtG1M78T_.A]\4RPS*[E&$(O`d,\k(H\4ABrtP
	;H:\^UgAmr<lXBmF=Wd=TSr<-ZiME*mIW?,E^tKjqVEtAqa#^j\B^Ul:=s91B5-X>(N)ohJd?h3["d@4c#A=0t0n;O$T$o>Q]EPh"U>.e/oO:b:"V*dr
	G)1[[p7mW7;>GO=Al9\M]nr9m>;.N?X*<S#XoarW7d@rZKYX`"2\H-!-]M(H>h>6\KjI7nKa#,C;[Gd>=<X:Kd7r>J.B?lc`qth2nP>3uh-^o4)Pu0+N
	JUr:]6q8<#N.5&%rjG:Y>0FXV!_h`#AZn!L0Dq^MW^A[K0CqQG5-9URAB5!qX-@VjO/s'^9lR]2sq2?]ki4g$JL5&"X3:IEZ5fip6<XuW?%&*Qh[pj['
	0*s$4\U!nIe/C3o!/+^56GrH9f4n$67#0LW5Blk4-]SkXQ3q@VDKcK_A9E<KCNl[=uZf.XgR]e8;q4_>n)nJJ'mT<jUX.ln-(n)S&1Do@4M0:^?46k3K
	Se1!@3+=GYGCu(8fU5OU.7PRS2?YM7ifnDH&j,Hqa#bYXah>Zu&IWO?%CK<oRL>Y[UgN+Qr76u@InoO[aH,\<1D,Tk_Wu/#C>*Obl;V9P$dH(DBT`i?2
	F=lIJ/HB1W7T\/]p??$PcBT<'HQgS&QgnaR[8I?D^*W*d)$a*Ft3(@"IpO)]m>/(9;KRAcKj,L#lh7J3SbESN-!68d+H+FIQuJ9:W`!ZnReIM1cD@`=>
	'&I5NFm)6[<`Q>aBLGCsF=(mOR*9$LQB@MCAT3bSZ`PGjo+3AV:PO1:?6%*#^1*o/7]T%<L!1T4Hb.%';Xj/X,d/<\:9Wjir10)joO*!@Rd<0IFDUn*Z
	COpO)_<-qZP365pe!f;FXEnfkpX?/OB-Rs&rClrm#0<L)3fBAh^(<P^loE2ObU:(;B>O`IacE4FBG7nn^3hAnrKITP<Ge@D<7f[+<HUCZq\VK/)5\>j@
	]X-7fImV"2kWn3OP)0$EOm;tQB\h_,H(p.(>h&IPc,[Wu9'?aM]VY&R?7-hsfl(bIQj/4O97oh3hR^gJ[aM1pdqP:S'XK17YEc4)0i$cTjpgdea`n5]?
	_qZ(o=WO@@\59bHDMVE@&Q2P%Hi)]JrRFtF^AdhqmVf_pI/E<?qq\H`Zkgh\G5nK>POEhp]t<BSn*Uhf]=>W4NS'q+kLs!=hHS6mGSr%'21t,$of\@>@
	tQ49E^@W#74g4"7C(/$pk0?lhY<f0R!@:mP'<;r9sLGFo^OSR09@gWZC+WXHHr=L]_@Y]"'Us%Db9?#Q+[I>J7Rl`1!kq)QuY7#bf=;7Q9N4-hW<5Ni\
	JjaHU_LM.-bU)<*ml5n(%lis8:/s?;hJ[8RdJ6G#?r2\-hLa0h"\LhE\;RpY;@^C6OXg_/rA?2'^aO='\<:cfrHJJQ/XAp9YEkV_G[tg(!U"j,;bR6RQ
	1,:8d]+=V-,%c2bh".%9>&NW;"?mK6tl#5BYsJZ\2c=)Z:K>%0+$1j*Jf159>@EDk,86A[ffmHmD)GLZ$\!MCp#BpL>1LEJD,8#O_mq94AtUqNLRP*R7
	h!Jj3jlO%m[En[256$9b9F]*5b3P$90*6BFa95Z"L]K,&&mM%$j0@kF%%/iYiOegV%@&>:7mJ[Tj&cQhCntf]MNo_L'#9c.#SBX3S+L"g/Ga3>tb[TqR
	2"X>.7E$`-JPp&geUI0,2XK1,!j6\%iLZZX,Y^K46Y#L(J\J6_=u!q4JS5)6/O8-2Fl@=FLMa`Wed^(=L9T]LT[\baS_/n4iFX34Fp"jIhUo./b9Yu:@
	Q`2.V:G!U_p>=(MUH\Ck#L'gr;GR7(gZ+P_*W&#nQ[e=js]IuX`*P6Z8rr'eY$L[](R^c^pR^7flU5\/^Kp^TI0)jk7*b#X["Xbc7_V%dp6B?m;]Of69
	Z:PG^&8q]hQ])SM?1$U$fT/mD-l6EdD`KIP;ciFt.ZAku]*`g^U^_;3CTFr\(Z[,5"c$b>msgXkQn,85Db@1WjR7+'aSO2B)l?6?UdqN`7tW4&,<0[O,
	&diegW8HAH<=e=rO:(p-$Wq'`ET5%eYu3F0)lO)IB%A`(\2g%%gC&F2&!fA6l]1DubJD2b]-@*bT*#Im^6=);_+c<ukWUI#B81#3:cS,&X2r[=Yae5^/
	3pf&1i3og`PM8g#-;-Apj/<jIk>DZ0f*Wu_tV'LO31j1?1ULL#YLGlBTZLtTb;jT6Pf30.4Th-Fu.5rkCCDWVSR\$9XCq@30aVj)`V_F*cZ!*Z]EJe1+
	HOeK/SRKi2.[?_TbG5t<8<ooH`?bEWK'#0YI=Ch*Ue9BALNiO420lPq1o%pA!WW]J`q^*(Z$F_LVZt(I@?;=h@jKeo&iPOIfSsjhLm9I?"DRU/Y$2g"8
	^lRu0@n4G<)Lam$0dXl!c@R/>EKRVB)Be1G%qsjh"KOP[IO?-&T&1o<UZ`FU[%`a,#`.6Xu9Wc9l,T&Xh%oL68bP1jI5E<ZO@\(TuRQr#7Z^+Fb.I4h;
	K,u=;U%M`1&_3(gaXu%j[n03n:AP,D,o@LtE@Ue)C04<AC_PKe6uni''--KX2V'gm>3$8XCd4+pr0:)3ddW8rce<8B4jf>3:anHs*8/AX3L*I5.o-!8F
	M92><.'+`qTqX7Ne`k!G?R#ToFQqlh>,!sih4DOgab0"VXb\_a`109$SPc'nicT8[B_.11%GUK'_FMg<^fF^$-^em=?CEY2&eaIi@c_/GP;U@OfS\t/L
	fM8Cm=l><.6S3B/$q0bXGi4[-PI6B*TjntuHBQ<V=At#H#E=hj(rBZK*fZrZTe[/T9dE05hmuNK)s!7P]0@6hXs"jTEWDZ^`%&B/S6L8C#'1NgM^.oC1
	a=qG[DSW'<*W2H,nGM42P959J\ll**D(.2&4FVjuM69H8rV?8Y_rR:^7jjfI^/!Bff=<bTcGRgV_COL=A.n,D9jp_Hnk_#jj&"VVmpj!/0X</eLAXkiF
	$(fI)KGBq?MuFm7BXB:/",B_GM=FT<o[GScNI^"6T_p0Xlsr]q)58YCWG1-)7fu93k!NcN9>2)_M5DO5b(m\:>(]ZgWseFLLktfNZ2d\/&Yc`]$q?C$T
	&!eU`OOpE0OVNUU;T&(XJn>VDXo&"6[o!K<8'Mr$fW5b,ru;GL435L(5qU,nS23GJ.p$f./N',L$ma8bITYWiDhS=Xlj7PN3P'N*^GuR`cnAX'!RY"b1
	i`16d^`E]?^0k3o<tH;E+(imIqJ?e:p3nld."*'kK,cfR1:Fu4%IUGD9)1H&3?%1H!H"]2ooKfVm]A:<1Z&tc;9:+"P]7.**2Y8EI:d30ET?l'A\gt=I
	=H6tn(Q;jhsXGR\<)\OoJ)oWMJUa/+*WR=sB'`(a&g0V)BOJD0>+JCb#eQQN^U=,hV<h:Q:S+uZ2k1;%$TCGaejYZe5iUHjA?1+X`>RTrhM-ZF#^10&M
	Q"uAB&j)?b;1V1Ss.M2!`CVH_52C7MY11n\bdU;(c.sZsK+M*?Va_J8Gg"B$=MP&.MBPGmdfFH(-.%Zs`]Z\SUZGs-LsPi8DiAOD)h(iJ)m/7Di"K_3b
	_P0&<Q%@%LY_-l8#Y'3r`@ahXWV-FJ6C/Thc7*Ud#D?cYL27K&9p:pCI9DS*g04B_?!uG)E?lHl&rY"K"jp11"GiR?7*E*46<$pXH%-D6!M^JjO77)P:
	QcjBXgX4`r>/Vq(D?EUmkM<L/#gM.+rD?n$53$f!S0)ZqXX-lI#o\RRdpUaXGq*H*\KIXE[S6A7(XAi23O)&uBN8j6ET8:@ssDOB.bIXBEqA-"p][*kZ
	7>?ce1'c$>":Q/^YfK9E*rjX[Tq\6MH8Ma=YWLC,t-0N0ejI!E-)2@$@fM;e[nL">k3p<XSY>bX\ffN(-/paq!!gZ^OB]B:u\J>MS7)P9/mQT_riONl?
	r-M"LTQWmbGY!Rht:%T&fo/RLnp5i]Zei+?)_(mb,T^clq8qLq<pf4'kY8-!CpCcc,gX3-E"pmc_$TIWO)L[F6eAu3pY*-,&%tgeSd$490Uu%j!NR4tQ
	\K=g^&iF!r[%K[@/8153V3&=!UD_<pRRHCnVKYM"=NC<mIf.>`h>Z85`%Jn<hq%45O7M/qDXeFnZNHf)><u`@X=NK>,._ZN%kjA`6h+CrE<)`-p9_kLG
	N4QWnqNdPaWmFqfi\W=$ApW.I\U]X&ki7mVaf(WH%:sZ)aKgRf,-j+F3=4r]3MMV%q].V@gD,K'__2Al;j&sT[MN,*\J3VH+*?f21n5^4iAaY\)(]*lq
	F2$V:=:h_O@PnDHfngjCq_enq%E<L.J?/_t,"XU_gdV[l(H!.PH6gB(&Z?[NU*C;#do&HWfmT_k(uh@buiCs,ReB[N]#W9"BJr[o'=(HFUP4RD6q^Z3N
	,4>o&JHm"WOhiTtaHb$TsrlVur;Z.Ja,obpBY"Yd82q737kMUK%g3_0*ijABhX2V:qKo'[fTp"]tTPod;211s/,qct5KpMfj*<6_lm4D8soC;2M[Bh&j
	Z%p)+_WXHFm?^0GMHqs0lb'9>VE0aI0R+G6c)9be'rFp8*./t[6b].^T6m2%@0RUD>d9951N3&c6odD?"@i(/?aq7kDPT\e,]5(H[B@M</$P-mnN_dX6
	'",mpr@(U;9$#n):hWl-`qcc'8F24nOK,_!E>@SDScV\rbe`$>W/-%XJidWUK$L/_eJ?^uUFDdj\'Z>i8;drb->(Y826+9ngU1=&dmJ^E?i&q-3ZW;q-
	a/@hpRP;"%g4"EE#P)jneq'\+1k6mG>QJXjh5Dl#$/d3R)pXt8%a\D8=4.n0=;:5Rt:#3b0.I7,%3/_H$1%YI%gj;Q#.S"Y2-^Y:[&MYq!C^mF>[;58$
	M3#NUa3GN`s>a"B^]K#V9m?+KLGbFpptWFkds^ReacqkdfL6>bL==QBmmec92g@Q`*S%'Ye5pPKfm?FB9fhCdP?TAm=%=`L!fqAPb+hdubVH&fpKHUYU
	c[F_alVD-!Jn8OTf;H7\FAF-*sK^]=n4NY8qKd1J$<EgjtILZ#>d%K2!5#+gIt/Vd*q\OA`AX3iC8B%(C@--OH;Z:Y%V*k?te#QjA"3MDnRkV@<rPHrn
	8ANYcgS<9)loMEflaGoY5-K>6$%Fqc"NunZ"[^#lZ)Ruie.J;no+g]`X7Sg3jCYE=E]>N?1]j\OO,tc$91BBb/@*s8YDY\V12Cok=W8nV@@REIDltNo-
	\Q^dTAIHq&Y?$a\%Y%H9'6KJG^#,%DeilG1ao:u`X<+@pO:-`p*\PJSP+f\Wi*O%aKm_f[W`d,M'c\"g#&apjq(,E`j!jCV]D4lM.dr1fe'9+r-f[pEe
	t:]$ICkNlT^Vn2BRu?=iHWQUX37mC!lJs&ak\nY7O?qr/>fnr$n$"g4<V3K"-VS[ck[Fk1%+DZ#mCc'laUV>8mc0u.Q0N6+HBQpZE45qRgFKd\Ui9?/]
	je/FR!%$N3au,Wt4HI`hjc?WpO"j%MF"8E>OiQ4"JSAB%b.g]CF#*AQrA-MrA5Z\W4B@()"_IdFMT#aV]mU*t8V0bai76Q;,H!HCHXsbJh+QD`/TCGsG
	ZM!`5gY'OVR["&Y/,rVWS22i0a;Y5IL]UU/Hr&&g[)iQb=k76YSDZsmsE%rMX=$PR:*O1<kLq5`qMb0eReXQ%K,D\`aVK+;CaNVe\*WM>DZ;@9e='aKk
	2=K:GDi]d(b7"5Df[#K:3AY9?=mDR.IT6mY'_K&.%?c=)WX1DI%%sfFTZ#B!U[kDsEeZLZ">3#hlqqUWK_T;;,`qaCEQo'm;EF<:G:3$a5[sh%k0OjG;
	6B(Uhh\KDlW3>bo?c[K.<;+aPr'<LoNNk_Ql7Xf<*ftD$5Hs+F#f-UQELd84hTH\')[BsIPAR_[1>hM+Uq`R^^2:G@&?Fo9aT*Y;-'FQ7J&003SX!Gud
	tPk4$+g\6THfG6O*t.D61aIVrkYYP#IR)2(8jA*Q^J>>BmfA=)kHH?)@\8u+jOT^$Oo"O;>Jh$WW`^JI$QmjT<^mgIQOWH<g^mNrY?FDWldY=CO`)ljd
	Q*O!b_$UoSd$n.TrmDjQ*_@&)-+6^?Sa=B.Fu+FOK_c-1gP.7dX`iL/@MIFd97TUcCeYYaj/FO-KQ20A<`&lr@jhHDUM@`6pd4WN#h!OaUpTH4I*5bBK
	cJS>_O#C:X&HK</Jc:bmaZg>sfWQ%7VC0H\EKG/&U9;_n/NX^A,omf$:nphOF:f"`OFNAXU6)8EW=i/oTg9I5dWr%i6aO_-8h5qZELY[_TR0j*qYhm/t
	,fO6<@<m.Id!*o7*%Op'jnd](7>\:=iX`k-$!):M!!C-B\OoP!M<`__heff>X4@V01h*B;n&*:a^Whsqj4$kW[hPRHs^?O9tL^s@&DjABi<S-4Fr^&pt
	?.W@+4[?3Q@!m)O:u$jUY$F1re*T\n)tD=s0k(dm!`d<4h=^e4kuQCC"REu/.X<7?pZ=>.,0H$irba,IcisFY>EPkZC[ClAD%8&^bPL'B70)L?hpRhce
	9cU$Zc$SVh%83Y79XYbR^pS]YS3GWVcE(seG.4fGl'h".jP,6H0(`CpV2]8$#RW;gU(`l5KY0ffN=oZT#jUm]cu3<='4502l8<&'[%kZC4k_sZkWEVI@
	D@OCh9uK>Amq&e3p>;<4-7Ok93U'TcLV95Q(h/(cK?6g4V+*.sN"3=K0m"TgS?7"h>eslRY[EIl)h(V+VjnU7_Tu.Yo:L`+5d'0Rh,S\h:,unM4IT^<^
	8>d`e09K'lPt[R/ZegYN_--C:Tn*S=@MHLoc;d>=#=+l.j<ic;lWm9ZdcPu($86%'hh-54Lq@Y5eVHZnjH[?E@)<QGX:8Zp;]A^X6Q/g/h%O&MLLEBb7
	oG'd56e83%9LN_YD#EfGfDZ_eRqNb]Mlpa@+aCYJcJr^PiiE!fGID3(#@t?II[3=u/6[QH\Vp82V'ON>![>&L,Q1=X&AmMBiUArAu*DBG'#:J7f'Y+\4
	.5``B.Q/%]V5HX&3@;?NhVQAlUZHpclABqC;/fJ+gf8AGj`jCrb/GB6;p'g^##A6&mC;UL^;srJM_"<fVBYss*bq?[\/[H!N9o]*]n2]jF;(CP7hc@kD
	A6I$$tne_C5l),8@ueJbWUgdU'HFFP[)6W#e/a$X6!jiZ=f_\P?4Zc%hDLjG!/=pCOga1@s`aj_=Q-noZ\J.8g3aYd*Js=I/ih9s8;fW2m#A*JogDVGn
	GEG#N'$#d2PVSfFFD._f%_k5OCUY]Z>uh#_%/oU[?O7OWGO@Vf,pBWlM]c)!lsm3W/cg^O,AZ5)/7`GN\/`kND^C[)G$hE`r`/^JBI\DuP1SI2E"rQl_
	lqa)>>`JFZFg$msg`?U<IPc1,ClI=77:rE/%7h#f0a!T1Q]oA9\%(P[%"Z^SddNUCi5@AS=_^Zk04c[NL`A,d_A/,Dt>?-:][Dl\]L7O]]pQFA=#4%Fi
	LB>r7nf$c(e4[O,-6,1nFQU*G*,5aXg2d:q'nU9'dbOa;W+OuOWme0PYqTZeP<fjl(H_4M"WpJMu]!3Qr<NU.$T\*]B/MNX(,hV7XA-nU^J5M$+VnicU
	%tGqTJABuZJD9Z[i&s,fCJX+P.#01ImlOt^Z*X-YXlK$)D?j[ujd3<l#7d)Y_ZiThaOTn+Dmic?a7!.XLT4ZC$:5d6!ILatZ:@KqUV/;(a=ZE@U7f#->
	\f#'_Q]%I.6(ED"Vr9^(?N1!^gmVb/63,CK9"b9mnKDc`?.JrKI-43p<eU$4eaXC-QrQnT1'TR+*6J)3.FOE"fq/63;OHWl\'%Er#hZ;S&Nig4Aoab>S
	o4Ka.D9),GHsdErb9mqhf@+%fs50>Z/TPCZ=R6`$_BT?bss\Im@_&FY,osR,k""??TQj4Rl))DIc@)k<+^*]'bBjo*MkQY.kqQkO`f_qtELu#V_D@RkA
	^pGr+-_gHiN4`!fQa$;cjT$.d[(+^6'20U_+*l.53%kJ8dMB#3!Pljf]d/u>9G+d80TV)#Ih.80dI!Q'44_rHu;Z_A$"0<i.s2&JV5fM8b+"2nl%"#t0
	89_)/4W'XZE]50fFJ^<sBcC=]`.YK]T"jfUo(YQ*^f_pU-"@2#M[2%2'*aKC!<5<7IeL0HZWM"=iUpcaB8olYmAu+Yua8POJC[q)nNFu0Y@[)%J'Y$<C
	:8/0(g,`7[2;*%d!sR:o/os9Fk&0F6BNFFQlf]aMT*\^'Kfm!B79r=!02a[KoG`;70O6A:;_P(_\"kL%KU(hLh$CT&GE4F)1f15>"LA0fE5hX)GaMGK.
	=JGiZLQ:C$U$0S@7SrE;IlpKmmZk?J]J-2<2S4_CV5&R5h4S\#P!m"2cF]a..fFFG3*5epg1Ci$F[-L="*gbiCd.6!()Y(Xa?^5\XA]7gB8hu7g1$_%>
	u@SN`aup6X)H4cu*#TGM."NUOB8/1TM0tR`a<e`%jh&:,/H!&?+&b/%DG_/1I$KQGP$+l&tYuMJqRIR4UM88q^+-dC1u%\ZDCVNCms2eAMJPNaX0"&D"
	W+^Ge)2"Y/[VYZLltS`,]-Hcgi2<)<G7,`Y%Ijs)!<]$hbKqk#kgEpPkNgFBcka%eRkB_\c45"Y(<SpRfCp"4SNo;Y3-HZmcLKRXoK0NFFEo%+FTp.o8
	W-4Qfe-,)YHs7&'qs*1r_ohk\c,^o:DpMW7De+(Prg"@IJ*\cu=N,gtiV-$tT(T;VC@.if5;[m:We/FNL)f[csWNTD&!4fiQ_mC7_&>PbTdsRHP<?r/&
	-!Q>398uas*>I&RLYOY6Eeq9/OP"-.)pYfH?T_39<U]]@e^Y9HC:q*PXK5A[r-8fhZ.pU)S^rS)p]js\SPQ1"C93Z#e(6(+GDN9A-rCI+,#4FYoW!X/%
	hLeY;XEf4=%*_XiXi_1"lD2_mHUD_X("ib?4sU`QX!"#6%W)&[gn4",?!4!0+<eMA:o\OF$[juPNoHWN#Yr(ZP^u<gAM2:<CpkGE8sN]:$jFj8m]J>fT
	mma.P.Q*@[aE1m$P'IM%[D@74fh/nl5634W#TWRkH6RZ5HKp%!%]Yr&Fk^2UaI1Yhb/%JR93)H"4n3Ii)qaUkU,]YH4\>i'F<-(&pD;5gU-4Z\[OS?EE
	etIF=s:N+*ZjW;BV9`UM5s/,,4DSttu2o[Z`KF]_W\D,t(!.=^FT-0#?(@87sbZQS?*Pp9%_C7NNMOmM$9b;;k3,`-O3AK`Ucd2$!(`(tQur8`lQ^\>=
	r*G)k?*B4d;@I>0dHbYJ;Mbc=9<80YP$;*[D/&:.VQ<CJaY):/\7McfSc-"(_1KE#49U[32<]d!2Dq8uPp<!]<M0.T('3]\m2aCe2.rImnaXC`Ypg'^)
	f!qDq<^G^r1O1GS4mdZRC1FfA22,:pHkeDOI9+NaWe9=!ZBKB'4d+,doTpkiCpOrYHaOirk"F4J,Xm#Q`+V=HkD]m5=_<S.#fea,;6BZ0;,+oe*2h18d
	oRn)FEpG\pj/[=FXKfU(H/^$Zm(`70=@[%5MR+&V$^AOd>1ZZ@Q+PJm8;NgMPh2p@=o6W44:%0`WdeJ$nQ-5QWgZQaj5Srms$QU7?o)S`NXr-kkj$<ms
	L@'k'!;ZcaieT1be;LnB%5)@2K\E58=Vj:'aKF@`7;oSfsp[KchEj/iefs=ET`,Bn(+$/`-YT`^us4jP3[3A]#(P)pUaNlc'ECRB=9Eo`_Pm_slne[FK
	@W_R*'2d(0h<9M6_hcE,<I=O9?3>A$Ps3Ci;>l5",jXt2"d.id]X\28W"OsQiVh'gJY/*e#o$qsB#5`&]k)M24;nI*be4fbSOq/tiV]h;nLL(sG-'ec@
	\@Y;g7Q)Ii#F/kh8*EU%Kckpk#Y(Gb%S'MJ<`eoq-OrUG'TjsEA[4,&f'K$f+15PS\q=4!3Gis5I4Xbd_Umn@^2"7?O*Ec0aU]'3?fNhHo-"QF7nPBOH
	WW',7B/b2Cm8mOXH!,.oGZiif?f\MZU7hXB3$ZRIGfCrVQX*fA_=kX(k8ZOmeS0fi?Ig&[QD,D^h3"QbG<EN.gGVZdfmjdu00o7Y'N[7+d?:M:Y0SFIA
	PB>D."V+BSgN)Efa(DsX5b(69Y7SI"*E8X`.n1DZ8XP*!hdE3m1uDO<@6;.-.EL"C<`&9Ud>i-Qg`FhNZ"f`f@fVeNXZ?=OgfNe&Z5A?rP<`([+l0QOf
	$MPKCu@d4f.F)C4T4UQ$6j!?o7m-:.&S1=.'e'Y`<.#mNJsEl5W=@<[;4&@o0(*`S#DST!nN!lCNLoq#g=<(2#`"D^$9t:a<f0.FaHl:n/ShJh%o-F(O
	K[MJKbO,C0%pbl?GL#7m=.#gUL!BJ?Il#M.J4K")g4.cI<u#]ode3UVbU2QDnVf#35Ag[4\JfDeWk\IFMtUN$u.7K\7,4Nc;]._>aL?qmM>+:-+C%Zn4
	2/"8i(/U(!<nPM`4?Tkf.e.4,dXa;)CK/.g4arFC!/M$X"QSqjEbbLt,QUVDDLE_6@-u'W"W1lj5^:qYcC!tlU$&u,'F_-\Q2QR59hR*h&c#,N).F,Na
	5$^MZp#$FsbRT&i_6.`7?Y7SG2bIiE<<fA&[p=m@_-ApkomVlu\a'oL?>*>EY#o[XU8.Rh^+K]pPdb%9acS.fe@8&3@0faOZG9k\+HAY33QI_)_n!h?/
	^!K0#9iCmU^q4AL&MDARXo$-;"*O<R%N[.R+.kRK2]dnBM7)L%Dm>BD5"U>Z"&mlB$:k$bdTgT\_FcD.U4F.HK=#"nF:Xl-!bEK^^>K[)BRXl]?G#bNB
	;XPCQ'[J%W*/ddrqb3V$DP0H:b/tlk>+`cQ-N$P>G:Fhl6G_e)rZ,HX-"m;(X=5a(UNeg4n.8B1e'>[O6kl'87G:G`?f>q61)b^VX1_g(.,S#=rl6cAL
	O)AsD\=d2)i("&jkI4rg19r=n81"L>B_e./8UWbauM4&]jUC0eOMPP&`;NCTdlX\-'$As-(r;WRghR:4=siG:r"q.pfaA>m_HUuREj84ZR0aUS>HU0rN
	RKit+1m#BgLK\m39n']`TOHh];2;YCQ9bIb,NLt@R:DWpaIAmhW=iM/J01m_I=,:[hd$A>K"n*$q(N2?fBV4N)rUlE=W*J"&Z&R0Mra@g:Qd&k"b&`?J
	HR.?U+)R[hN-.<]DCr**fZ[RD'^]dSA4%O]YHl](29'pClkjg]\H\'W#kq,Z'MQIB$r0(ZeSo9.)NMmDo8[!qZIEK_A*UYPiA+n5K0W[Z=):\/Rr"AT)
	_&(]EclYib9jM?fV_7RZ*7dmR!L,V/i$6T8FpP+;5lH^d7b.X)AkBOQB#t&*/%/;6tpb$.C.E^8f+L\S)$&WUo8u8:NhEFc,"JiW.a"8-P786Q$,02ae
	39b6%(h]gCX'e?jlQ[Td7b7$CLBPHk$9C_:PK6s&M&$6ub;8H^aq]q!rReP<(`#RopQtq98Fk*rWtVa1'%s?p,E>fbht<TeiedYa-l>*:k7nI[%``6P\
	_QL?bXI'hC#1n)@@LVL,5GfA6J0H0U)a2$LDr+1:g/G;[-D\)aj-@HX;Fikq&5m<#Vs4r7KLf?;#m9^P$;OcY^fEkTg`Ls]P<FT<HA`]4=&$DdD5T727
	dRNMOXgS6Rm?2(BPoo>@aZcZ+`^S>Fa&*D=;kZn4BruK?*[**PZXTeDX_olm:3Rin]',sHZMr2EL@t%@$Ts*6t!7g520R%!cTUOcW3OP](U1q/T_IX"E
	D<.e.AL@ADX\RA'2s(++Q<i(El)A@,gML'pZsnG(FFOa6&#4#4ajt,CUJmCk0#9,<[HRq_[<84R!9.hGf+INR-Djp_^qlT_V@a/P'!JRG*cbocMF\opB
	I\-%)!7VJG3cuj044K_/Bj?8J#ktK_Iq&W9D[YgQa3L13?\C=([Uam3l!q.5jT.a'^@rX@i'.>jH.f1kJ4VXEpGLTVoJ`bYr[%"drEV4!47WMiuY6J?l
	M'eqdTsZO.X0LXY8qi/sEo7A#Sl?]%MNs>N97UQNKmo90R#048>'df!5,NS!2m!J$aT7NRs*e5\2Buh6C*4XWf-<9iS;7^MB/2-*gYi[jeM+#o??m\0:
	ES_e/AbJ5NZI)aZ@^TJ1%JH$Xl^(;?5ISmopD't@XFga]m>W6><T/Rr*_,%_(SA=/E43"b>MO/\-4PhJ[c*1jilF*qrti\5fVr.i1VVo`4gs/T6`F[0H
	sfU)3&=;YQ-\$9j&SF:T&6<(TPUd-L!)eGbp0%m&O3,K44D7M"Q@.fi=VBToAh)ig)]I1^m];8[kL^_QLGp?7,URra787G-Xb%a:';9?q_CiFSMgUk.m
	YiYkgj31,NBUMjc^M-MgeZ=1_@6iB/J6L.3)NN5^KjAJ>.qb+KG$QAZ<r?gnhH;ltd;h+54id4'f?asKB'=RU0!/0u7bV5)#MsL2rS@n-Vhr`@NQ$`dT
	R5^JhuCRF-L^Hr`WR7Mfb90+:`=^N`eRQ-WE@!SCNTlqnX?j/(`1_,&"?I+Ys&5P$A?f-<sb@X54VpVLSZJEQ$$JdeVCZJ5IiFj#OLm^!J"K(<k#)88d
	iSBZ8j,f2L5bpG\8.GD_Y9nEXNu"'P+J9]fYBZ5O::ml]SC#j36bVFtK8#k\HC)WZ[Nne-B<]dIHGc8im\0lJM-QMqdMH8UNG<UUOp&h2lcSn+/\[Onc
	m6*\dFX<WIm\;be$RJp%-pX%-83]kL5NZH5TQ1!-692l=uVJ,UU\S:A&YJH$sF>:FBsa`/oOq^g>?.eE>0Z!:XbIm3JOa7%5"'>4pX0*NHq#iGJWnd`)
	2C,[8^V[k<TRZbChgC!_Momj"Zp.c,/BM_'Apaq5%TrY_83*9jpV1S%h$i?)R3A;S>h,!R3g);a0ghLhsOpb8`o0Y%0]N4Kf51g'tZsFPo2M+,tC#VUO
	8)6ZTDkLT(L-8K:e[B*;9A*3J=!VRQIIIV0Q%Xik9M+Bb[\kO*hI'6>Q/J-F<j8/Ee\[lFM:$+4eJgBB.+rJWj5;8Q%'luI6Nr8IKkk/]oVKPcOdUaAA
	rYX65bu9*DWRb8ICm1if]c;`@SDS;5tT(-Wh^TY^@)S!h*l.+?qejB?ADh/a\JAO!VjjAn&&n\+Lu)8V/cY_;_(q"T::8ZMmC?@qSV9Q-Z9LDK9KB?%Z
	er9#3><bhuC0,J$=.bJ)&"Ept,Mts0l9](kd7J+"?<0]oSP?;SO&r,f=]lr-U@-^BjR]V9Aq;'n,<QrM$'VX'^q`=Jser$S[.a5=(JS5n#W[fh2A!:H2
	)LkTg!k>!PDaVGLH5SQsGo<3:P4anE%!fo)[nSqR_)='2gUWO8:1463[r&iHX!`b".+Jr6C'rX`5-H>*hD(!U3a<W6rEFO$>h1od39YeaJR5DVssV/@s
	HYW3K;'ZHoUBq7c!0Ds2-mP'9PdIOT#f4(^OX%07][I&Gcb7%&dlt4>;;su%GpWte''6#A[r_5:s'q`p_q1oroZAjr#fBb=6RRH_''\OD<RG0c4JB]+-
	+`8usZYTig"9]Mll6->#?2g4eUjQA=De&j.1CuT9difGD@<2_hR@;>?&]SS2<p9co*he-N3N0$nQe`RO\pCO8Ylb#!Ch?2Lb/C4=e#o3T8MZS#`U#Dl9
	#9[i%H]^Pk'D<jEOqB[MTY!;_?(0!dOM#H;?g<4a`DDtljKsQ._aB\V]Zt=0MbG<nO#hA>)C)8mZO>3M=C'S8N5AY?P3rh58Sf!S?Be7XBA)V=l_>&FH
	m=b>_t07,k_Y`-8=GD]Dt.g53=nVad3@]YY5G4p+:,oRRh+YqQijp&![fJ49;-k301Ed(XpTa2du5A+di7F$BtZOebNcSOY95[9=1`D&0uScDh^2(9Hu
	c7e&@@t.iQT?0@1S^Wa*gP^1u=+W2t`X0.&0jVi/Ruc)>5F0+rc\O+9PJFH/]PJ-Nm6%V*D?7c].)S_"E+6DE1MLe<Cmb*fntre=ae(<BRbkaNY'7gu\
	42.'s+TV4D5J7Y:7YuJrm\JKWZ61G/PP8-?$Cj8AXCE\W@b3@m$amk9f!=J'&7H3/bkt#_h#%Y:?&Lf[UA-cTp!HO<\P'/t3To]'RR/cpE[Kc4"Us:Qb
	\Y^EOpS:hCSQ+l'$t&b8/,b-+q=XSf]9AY-jU%41U=)3g./DA\%*A.i`$:gbUnIcbhV?p&W_%&s6Y5_(D^#@l9PLX'*_Esm$>'h']&aD;npQ6Js.Q@7C
	[!=&9j(JA5%&<niL^FLFD\[mT<*m"rgdNe$69MRH'T<WB`:E\"-a@Z!Q?Y0QDVcW<aGW>CRi$XnbQ+P0RIqm?eh7;_KhlhS)JM[`qc:6jd*=d^33.o4#
	UGQ??pSPnQI.S/-QB@]O'Y^UG[fC"U-?qD]*I_j!@oYNO-[O?QCK.HiEU'U$38`79#%M^\0>t@OGaJ.m&]@6U%]pGnu@q]j;(/f);FA-t/0P(f'U#\]h
	5>mnj(h),(_/.<5Sm="tiXVG>Q>U>^XMW>T</kRqfr#t#YV/W\SMEB`]6(Xq@0SOb!0cX0KX(j6s&ZqS#Vg]GhGFV>BOX/hKl<p'ZjoX_@/;B>ne/g0=
	8/P#S;LI>F523:pG^0\"oaOHkY6.kr'pDH&H%Wq+W\j>REOKW,IU*t;0&U-&:lpng&1X(OK0/?(=VWM?@`gUm_5/@u3=)4JmDX=&<K;'6)S/5s/Ps3LU
	^T*de_*[fnI"CbgYOC?1[1)H/p>raUXBQf)9qbUHF#:0#0*Xs&%?k[J!F+;*rQ\2PRe"!@,Eh:I8InQEkqtKArZm_*fdhJSXRnp-j5uq=6@EI]6Z5h4Y
	[=ce52m;uhJ@FCd$hip#t%ARXXS.I/f+:fHAAi7[=`"5>2M\LGfUgJd5=jS#8uc)&ZA^m1\1C<:!LPgqAK2Od108%kQ'4V746/D1>2U=rL%#IKm+nYpY
	NZ2GBd-m`q77AZbq-c#f(N[lX/e4gLY_;m#jcA;"I7CfQL[,Ap7ejl9MDH!O7m6Pc&0s$j=i!50>@kMd)*'8\6jfL5uec<.\2=j,E!e)O1\)(:ba(=-s
	/oYQBmE<k@]'I4I6<!CDXn[YF:E]Ecb3K(Es*jHEiKCNW4**!jau?@L9SVo0l$\;d=2FD%0C)&>l]EIAHu!$T,"abQphpm/5g/ECtnZJ3MCe)kIUr`Li
	1R:d9/:\V5W[7T!kPTOsZX>k5^LoKH\KI%/u"D>o[=pb&rg;pCrnj"uP4kHj?-'YCKSrGhUiVNC#?m"Z1g?1!n>hs^0.YuF%h*6h9[>@*QeKm8<k,?1:
	CID$!hUPr/,Z,[#PCr7G*E8]WS;'4,D/(,*;k"adM7-!3mHHl05:B)32KXYZH0Ud/OCUUD%DFU:2\*t]X4]Q*#SlTDX#*)@mFFfnPSS#eMNDH-nGooQY
	i>"Ub_OC3O]#d@U!EK#aJ_*:I-EiZ(qQL/%-1WjUferI)1qHJSfc)B?fS>=_elYa3aidO1m7YQr?d[pcs\o1\J55kHW]hE0qMlG*'l*Jm+2WtNa<t/6g
	b$eXgdop&qebUn5L$kQ:4ZaZ57;ZkhbX_>n:"<m890F<?pIN0o3MKp2T9=da#$4o-GBTMYEn-9$bWlV=MkqIhE&$+;L#0jn1^-fd^*-cU3,>Hq"R;onp
	ZD7%(W]L,)b6$&GFH5^-2=+tKT7XR?;Up3^J?dn[pE+>26tLb4u14YChB9$j*Hm]!/.PB#6)1AJ!JE-1UIpuFF$X]Dof)`td8j.\nXDi2![6OCOfd6T[
	Qf`nOH#p<J3#B2$Lpa+&%pt<>)!sY'nq#W@o\muY#PhHgaA6gX5I[![`1&!pGb=H`h[*VA7P];I'g?V44J`LUOJqLF(Uo2Zd/]!)f8ZWG=9m)F#:)"b_
	7g_Ga<>FV4^Uq"]9^m=qd8^:*ht=D5U`'PpQW'B'K)T;>mUPee3$'pKF3QF?[p.Qom>Q>,QgKuVoMt']d!r5hR&6UsnGG3k8@8TIJ7n/m"^\0dk?CV:2
	D,oT:D43o:BV--$D1`gQ7iX$SW2f.;AI&rFT4dS=%GWfc_j7-/rnMsMH@q$260hn$])e<*&lHL8aAH&Wln%=$RR5&C]m7U#BGb8m`N]8mC0E2]i\*!`f
	l+"g*,4.lq)s[5<>,2@I-ro!hJAJJMP6PTSdHL/]]PJ0/O&j.uOngPRa<K>c)%P(Q>NXqIF^@eGk$u(Z2[dB%"$J(rJK/kQ9/E,@>ga]u55IGWO`4hn>
	Pt/d.eCNUdgAW*Z1Qk$Wet<W2ss?iP'EB`dZKrdXrds,V)8I;4Q19$JMdSIUR*3&A7gWdbPErhqqMZcAsQ)E;\F,+54sXF*G@')[^f[^F@0MKRR^,]Y$
	nlWIYqB/!_Z=\g&S]']H602:M-T1`iT.$pcA?VT#jEn-uG^FN+<)"k\$\A0RnHq-`LH5N?(_hm'25t&70Zu6>Q2hC%3L4%fR#<3]K&;Hl-TLQi'M?RO=
	s'9g6&"9:8^Tj(_=jsVnS`kW5>YQh>fhCO#6rBsWJr+5tC%\kr=BO<AQJmF<a:qHn7Sg(L'.AhB`%"<"H.:b1"':[f&;[K[!UE:r>G_lL2L*YWc>RH[!
	7J!,"AFN&3d05/S:bR5Os_t&'"9C/]93GEV7%<q0Q\#ufr\5J/!.U>1qoaVl3;"si#6+3A1>qGcALCW#WY-Ld(MD'n+SoGmg"2fYOrb3rbLi7$rBi2-s
	C(W2nlJB&&X"lT9;(;basl\Ob$^FB-:jqpu2[?Y$mq*$QKP;f-5<M,?JFQTY(b>P"HN%UlnQ1=/Z;hXp(:TlRfkbqOYG<:h%W8V3Dn7G-+F-nWFm0-_3
	fmN<FMp>!T6V-P)&GWX/8IcG//Dh556Ra5sbo3.9kir$HDRVflb?:%RKbV8j#B<k"utbd]j,alb@^&2tMF[MNT+:RcA4705HSViZMl()Edi2170iaWnZ
	=BAATR+02[L*r,VH@KVr(WSkVAB;XKK<&ob-n&bGUorUbdo9?]f;VC"\]!=ok'*)nsEOf?"R^nPu_sP*NR`mqF>EZdj;,in50\92C]dt4pBi4$cgb,8f
	NWJa2<-5IK)]NRm>IKM3IaCgAJELK0aMk^FhV^`4M6:`PPgb75\X?-R;gW2NJuaeLd2C$Rd+fnG:Ips49Ge0n$5ELfKt>Xa,nnWk/cP;,=O;jI_ZOr^3
	OXLf:`UgOR$m9Y:i3eAEj;V#\/#s8hB8d7!X.+ANk.Y!0EUS$W#=15+TlWl`hS-S=5%]\iM'@1<[h6IIE!<]MmUQ%(L]1.-GK6%o6XR1Ac<Jg42\&rWR
	Yh\4XC(Egddu/3iRZ+"7fthe</BE7@"@F5`LS<L<Lie2Nus]msF,]_YVXE$IrE+O1eM;Ji`+XN'gbsO"..KO)!PTJa/TFEO)[:g.F=0,(W#[Hh'n/_It
	U$Y9.E!6=Lp13!^rm'al(5<3bsr/N<o+:;pZ:1iXnc30CRV7i[gpf;AY0#]9rc5&N]UVD9^u&(>gHSrWEaKSc/#U1KNA3/pYbFc*id+$Y>KOWAQOUglD
	N=8':14pq]L(C1K/-EuME&XeZ`JY?I`>[[cjD)*,<?]9csLUd#Nh]6BcK/NVE1TY$n.$W%gJk6a<Z-:5R;3kPD->9B7)5=^"_Oa-+>)=k5$P2R8:lOL^
	L?DG[]F6*CTOh6,]YlMPGJG%#;)f;-s7!gYU+oD?!LUb#MD/\R.UihJRrh"$916kg.k9!@qoiPQmZXn,Z&$sR>5PP2gML<L,q"9/cp)fn"H)1)QK>H*h
	M2&j2X33^J)mV?*dh+$B1<Ye(bQ'mCCEP:(lkn4?fWBFm\I!'+Hfs."4)Skk%4o@@SVRE@g[@%)Ld`5aj/4j4.ft[krulc7e\"`_qo;u^IR"qRFn3C=K
	m02VPCTL)HeYH/1O1F0?j6"cr7dhiFH>E;gg9:,#*`<8N';b:lZ02J1"8K*c;]o06o:$r=EAY7>rH2"J^WAdS6D,<F.'tP3q]NfbaQ=nl=qd%X"P8Ml6
	p%]P6_s"X&&g[#X@YEjnDUOA/VcW1'1Jri1rT0NO8ei8knUdc.-5Urr)IDi:&h:)5t9bOAVS+n>\d[**'T8/`$t2A6)n9nZ,#M(WrM!#&s^H#uMZ&]Jj
	?R87_2D$c(D!k4&sb7_bdGYj4'Wn2KVAJ^\QgX81.+pS&:O1u\0OXb._Blj7i.R0DN6/o*cjgcK/'\k$fFXXP&q%09S#M+_i@!K3Ms4dAF%BQS\J:_I?
	oLVBuKne5Njqd"t1f:MD2_8aYQ&8^9%;uU3@fP1dR#@:6Jk3gP9)Ock_&E2\pBG:dR]XY_H9GG#l8iTEmOT"If$<HReMQKgO6s9KPCoKVIrp)7-RmWdm
	",0mr:?ZnrsqV;(u-<tSElT6Q^\<Ync#3L&kS@biH9Gb!-5Q&TL(6=e5ER[BXLP7A^LI<p86%IL4T.mE@<9J:Y1jNA+Y&H3jV+e4T]qSeksGe.N]bnYk
	-)"n2Mngoaaf(^3t-Ol:9`oaeKat=1A30-e&@(,d'Ws<%E6>FF4?om!i$;ip2V-Tm3Esi'q+L%mV99iVAu8LR0@n^RQYMhu<Jerp?ohgY`#,^]3])s2X
	$rqHs9rfDkG\J,O;8qs4:D2q$le#=h:O)(2h?4a`TiDl4e`b"$nBDC*Q@0>Gl";V?.q:h4+k6TQ,YMCa]M<Q&=1g9:`ikh=/l`K?"R^407gMKC6IQud[
	P,:gtX_jl"daAIPZSKlOK<Ykj;;TQj#,U4U,KbCYo.\Gd"0t0gI^tY(JRmcj66etQgKn3Z)VdMZd<]?cQj5JhD-&sn=XBJ$D["XUiq13@<pg$:"b!WM<
	eHJ@)Un^"5UtV6tj?T:h=t/E5a&n*Xn>*6r9Kt+fR:`2BA$u48`<*%X((*mr*XmIsD-ZsXDTluPTom&OI"$B2.+R]AdY!bDZSs6b:D;?(*]#8KRO@u@f
	X0Ki`d7BK%b`=[mi,dK'p([;5r:BhCP:b%(#G?V)a!M=*[ET4Fq(R%R;4RrdBQQ^O%'9T$T9^C>/Fp'KgI%5P#?66eUCc>'/kf9ccrW,@7_(^?/jA_*(
	^Z^Q;(9'3=3OhFAgHfZc(u)RRh[H?Vs8X'>(8*.W&Cj:8RHkqWRrHqPg>acZl^di/I8'h2Lrlb/'!6)`t^*l!24'a@;at^oe;H^fpaXCSCkHP42rc=Qc
	5/Z78j>dZZ&$bN,?+E5G2Z>*ZoH5Z43]4Lq:(-rGZO\4"D;,/IL?d8Ee7!J.\u1]b"$IIo?[j)^FR\:i0SCq7c%aS2U2Mn.&h,/"iA\Vr2Bq;eY7[I?q
	ERS?n'838)7H"`J]\1HP5X\G8nfnsPH&PAACDrN9JWc#('EV:#8=5Rt[RI#72GO_5Q]_Cj(hYUTeW206mdK.04X=C=06PGXe!GtO4qeekQ:hH#OCcOh3
	\Wbj1GQ(kqDKdK&^)25$h+hV/_"+c*#fbhV@<hgK[gW,br)sVT^L`49O*f-R$-;lfEQMVLXqBl@OY,I'UeO3lS3+g%m!j[@[6%`A^A-Eg>A;fn1o6dVf
	L%\-Y#c34QDB7-A#>Pt]HtPEUIKqWak2d(RZLGP!,pgPH)<?ELJNtGl.H0rhH`9!^+ZO(95.<sd.igE8>Nn1A'k4$SHcV6]oXY+/=%1u8<(.pTHB).G%
	iN=pNt(PKU+dsXX?_rn<,):7M0&qcJDHu)VJtVgbX3PQr1;i8H^e*J;8l'lqNeIkRDp>b*>rkTk[b+K7$fp/eb2NRX/'on$\5Hq61*gMI$tjA)GeXQZG
	o[c_Oq<7C=6A\`V5_Xu_MZaQHOV<*a57WNW=@7k/ff$5eVk"Bg@OfH(NWe'T(),"`C#D9pg4f'GRn]&,1FpO'$&$BIi,/,#kiPHT"G#l8,X$8BC>)OFc
	&+j.='U/)Lu.=DV$kr,$R#@);8,3O"6Q).CG#,S>k;k9HHhQe9^OQtn**pY;upQtLI]Cj$$rgE1V=Bb,m\?,q9+ec/C)jNTVKaonD)6PVN9h#\&g;FGd
	]KU?=Y^u!dTgeP8m_NMmD'm-1)Oh_)BgBt&GQ48!L$d$!QqG>KpLW+L!:gdCg/,"ICX;T$1p+BRlaa*I_)[cuCr7Lh;$`fedFa,Y5%e7YP>:<(YV+?A`
	O(<m]66hUO62'%aB;,:o8Jmp[R/Ir")Aq+BCa6H-5JSR8":R=jY;R%GfS)\<N,aG",AotOA/0Xr#4h@AiT_r&;<#MRbV23g9CDnX'ajSP;D9;BE'JWA%
	fG'*!i`/?*@)R<CLPN-W.]Qr:^-.=+42LJ4EIa[#giY\&+Q!5=#TsUC.AXK(u2mG"B]5_EY]jA/?46IigW.:E+cW_XBjVYm8,>EW=kfj_BqVjn>$B5Fo
	JOr6l_mrVU?uIJA6jiWo70jTee$V^fCQ/757&i<@G/Ep*=>-h?0jEB!HlrHLQt0E(Z;jKJLVX2nZCn^g&&r:lc&s,.tK)u6slr8#&0E"1X/r>S1>KU(<
	/pEJN";)Z!`nk+<1]C:e@%Xp>>+9ukPVTX,?m=*P[1J24HL^3rR-WK-:55]E-#sB,sAB7c>Z&2i+OdHC4G<r\rT`-,SXk5K>,fH9-p>p^=IGdV%f"Prj
	T&4C7mJW:Li$0`1$U13/I[Xah.BLq&f'"rtcB:&rG_+dHp@n9l*A+PZZu0Mpmg70Bk0jb$7Bn9JGK.(H_MIL0*h]o+%J^nlfMoi,4fW^EcU&Zocf<'u(
	:eHaGoLl[XK9F[BsYH1h,h!<3P()NQf^$0,XkJIl=NN]4jhF5/*]R*B7*@?QZ.pgY?US-Y%s3bgpDnRkVZ+q5SPJ#>5mGAl[u'(K!eE=[>$4[8K.mWLg
	+.;W9mj)JES7fn>\E?3^%f@,bl$jNo#co?ZJBbO8W/Lo-F$ZJtK5UrsX@jNr@T!o1eQn_U#]rs!RU;0)#=4qtEPiLjaW9:t7*)Umj9S.H$U#5*%^*Dq9
	"5K'8F%^;b@$$gutM%IE6USR"s>2RqX%^;)kWO&3c',DNU>[LJVEbJWGhnmHaE4B*BdJ#n4$EE`/+/4Y=u@;-a:S'>hooHM,8,@*R3Bp/7*8g34m5Lr#
	,f[3RkrrIh<hVe'''
		exec(zlib.decompress(base64.a85decode(_SRC_B85)).decode("utf-8"), multiCMD.__dict__)
	try:
		import xxhash  # type: ignore
		hasher = xxhash.xxh64()
		xxhash_available = True
	except ImportError:
		hasher = hashlib.blake2b()
		xxhash_available = False
	try:
		import resource  # the open-files limit (below _PARENT_FLAGS)
	except ImportError:
		resource = None
finally:
	if _IMPORT_MASK is not None and _signal.SIGINT not in _IMPORT_MASK:
		_signal.pthread_sigmask(_signal.SIG_UNBLOCK, (_signal.SIGINT,))

version = '10.06'
__version__ = version
COMMIT_DATE = '2026-12-26'

MAGIC_NUMBER = 1.61803398875
RANDOM_DESTINATION_SELECTION = False

BYTES_RATE_LIMIT = 0
FILES_RATE_LIMIT = 0

COMMAND_TIMEOUT = 0
NO_CREATE_DIR = False
NO_DIRECTORY_SYNC = False  # -nds: no directory sync says an -ncd refusal's 213 line, so a file's note does (_door_step)
CONTENT_ONLY = False
WRITE_BESIDE = False  # -wb: every rewrite goes beside the old file, renamed over it once whole (_cp_beside)
READ_FIRST = False  # -rbw: the source is read to its end before a rewrite in place (_read_through)
# True in a move (-rm with a destination): a copy is on disk before it is reported copied (_sync_landing), so no source goes
# while its copy may be only in memory.
SYNC_COPIES = False
MIRROR_FS_PARAMS = True
ERRORS = []

ERROR_TO_RETURNCODE_TABLE = {
	'Success': 0,
	'Runtime Error': 1,
	'Command is empty': 64,
	'General Exception': 70,
	'Permission warning': 77,
	'Platform error': 78,
	'Command timeout': 124,
	'Command not found': 127,
	'Task return code error': 128,
	'Keyboard Interrupt': 130,
	'User requested stop': 147,
	'Fix fs Error': 150,
	'Not supported fs for fixing': 151,
	'Cannot set fs uuid for ntfs': 152,
	'Cannot set fs uuid for hfs': 153,
	'Cannot set fs uuid for ufs': 154,
	'Cannot set fs uuid for bfs': 155,
	'Cannot set fs label for minix': 156,
	'Cannot set fs uuid for minix': 157,
	'Create symlink os error': 160,
	'Create symlink general error': 161,
	'Failed to create symbolic link': 162,
	'Exclude file read error': 170,
	'Exclude file not exist': 171,
	'Partition not found error': 180,
	'Partition copy error': 181,
	'Copy partition info error': 182,
	'Cannot create zfs file system': 183,
	'Cannot create cramfs file system': 184,	
	'Cannot create iso9660 file system': 185,
	'Not supported fs for creating': 186,
	# _run_mkfs_with_fallback() has exhausted every tier (mirrored params, the
	# -O-stripped retry, and bare defaults) and the destination partition has
	# no filesystem at all - a real partition-level failure, not a degrade,
	# so unlike the FS param warnings below it keeps a non-zero code.
	'Create fs error': 187,
	'Copy failed': 190,
	'Copy process crashed': 191,
	'Remove process exception': 192,
	'Directory sync error': 193,
	'Source path type error': 200,
	'Source image mount error': 201,
	'No valid destination': 202,
	'Source path length error': 203,
	'Destination path length error': 204,
	'All destination paths are too long': 205,
	'Source image not found': 206,
	'Source path not found': 207,
	'File list not found': 208,
	'Listing error': 209,
	'Remove file failed': 210,
	'Remove directory failed': 211,
	'Remove skipped': 212,
	# A file named directly (an argument, a list entry) and another source land on one destination file: the first stays,
	# the other is not copied (cp fails the same way). Directories that merge are not a clash; a file landing on a source
	# file is, and refuses the whole run: see _settle_destinations.
	'Destination clash': 213,
	'Dest path DataType error': 220,
	'Destination image broken': 221,
	'Cannot fix destination image': 222,
	'Destination image size too small': 223,
	'Cannot mount destination image': 224,
	'No destination image path': 225,
	'Destination path does not exist': 226,
	'Destination fs type mismatch': 227,
	'Not enough space': 228,
	'No DD source': 230,
	'Too many DD sources': 231,
	'DD source not found': 232,
	'DD source type error': 233,
	'Source partition larger than destination partition': 234,
	'No source paths': 240,
	'Invalid arguments': 241,
	'Diff image error': 242,
	'Patch format error': 243,
	'Incomplete patch': 244,
	'Patch conflict': 245,
	'Patch verify error': 246,
	'Entry state error': 247,
	'Disk layout mismatch': 248,
	'Raw area error': 249,
	'Identity change error': 250,
	'Disk in use': 251,
	'Patch error': 252,
	# FS param mirroring warnings: each of these reports a successful copy that
	# degraded to mkfs defaults (a probe/build failure, or mkfs rejecting the
	# mirrored parameters), not a failed one, so they must not inflate the
	# overall exit code. (Create fs error is a real failure, not a degrade -
	# it keeps a non-zero code in the partition-failure family above.)
	'FS param probe warning': 0,
	# A FIFO, socket or device node: not copied (a note, rc 0); a move (-rm) leaves it in place.
	'Special file skipped': 0,
	# A copy that may not fit, tried anyway as cp tries (_space_warning): the copy's own result decides the exit code.
	'Space warning': 0,
	# -rme met another filesystem below the destination while removing (one mountinfo did not list): left alone.
	'Other filesystem left': 0,
	# A move left source entries the copy did not list (written during the move, special files): a note, rc 0.
	'Move left entries': 0,
	'FS param build warning': 0,
	'FS param warning': 0,
}
RETURNCODE_TO_ERROR_TABLE = {v: k for k, v in ERROR_TO_RETURNCODE_TABLE.items()}

REMOVE_FILES_WHILE_LISTING = True

# set limit to 1m files
SINGLE_PASS_FILE_LIMIT = 1_000_000

#%% ---- Helper Functions ----
class _Finished(RuntimeError):
	"""What ends a run that has done what it was asked, or has said what stopped it: its text is shown and is no error. Any other
	RuntimeError that hpcp() meets is one."""

# The one mark of stdout's line: True while a progress frame (a bar's, the listing's or a removal's line) is the last thing on
# it, the line left open for the next frame to start over. A frame sets it as it is drawn; whatever ends the line clears it:
# _end_line, an error line whose start ended stdout's line too (_error_line), a bar's frame at its total, and a bar's stop()
# (its summary starts with a line end). Only the parent draws frames and keeps the mark: a pool task's lines (_line: its error
# lines, a discarded temporary file's note, _copy_file's notes) are printed by the parent when its result comes (_settled);
# the space warning, which is for the operator before cp writes, is written at once (_space_warning). (A -v copy draws no bar,
# and its diagnostics are printed where they happen.)
_BAR_DRAWN = False
_LINE_START = [None, '', False]  # (pid, _line_start's answer, whether stdout and stderr are one file)

def _line_start():
	"""What starts an error line that may land on a progress frame's line, once per process: '\\033[2K\\r' when stderr is a
	terminal (it clears the frame's line and starts there, also where the frame reaches the terminal through | tee); '\\n' when
	stdout and stderr are one file (> log 2>&1), which ends the frame's line; else nothing (no frame is in stderr's file). Where
	stdout and stderr are one file, a terminal too, the line it starts ends stdout's open line (_LINE_START[2])."""
	pid = os.getpid()
	if _LINE_START[0] != pid:
		start, same = '', False
		with contextlib.suppress(Exception):
			out, err = os.fstat(sys.stdout.fileno()), os.fstat(sys.stderr.fileno())
			same = (out.st_dev, out.st_ino, out.st_rdev) == (err.st_dev, err.st_ino, err.st_rdev)
		with contextlib.suppress(Exception):
			if sys.stderr.isatty():
				start = '\033[2K\r'
			elif same:
				start = '\n'
		_LINE_START[:] = [pid, start, same]
	return _LINE_START[1]

def _bar_line_start():
	"""_line_start while stdout's line is open (_BAR_DRAWN); else nothing."""
	return _line_start() if _BAR_DRAWN else ''

def _task_line_start():
	"""_line_start for a line a pool task writes itself (the space warning), which cannot see the parent's mark (_BAR_DRAWN):
	where stdout and stderr are one regular file (> log 2>&1), its last byte says whether a line is open (a frame ends with
	none), read through a descriptor of its own (the shell's is write-only); a line end only then. Elsewhere _line_start's
	answer: a terminal's clear-and-start harms no line, and a pipe's line end is an empty line where none is open (9.97 so in a
	log too). A frame drawn between the look and the write lands the line on it."""
	start = _line_start()
	if start == '\n' and sys.platform.startswith('linux'):
		with contextlib.suppress(Exception):
			err = sys.stderr.fileno()
			if stat.S_ISREG(os.fstat(err).st_mode):
				fd = os.open('/proc/self/fd/%d' % err, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
				try:
					size = os.fstat(fd).st_size
					if size == 0 or os.pread(fd, 1, size - 1) == b'\n':
						start = ''
				finally:
					os.close(fd)
	return start

def _end_line():
	"""End stdout's line where a progress frame left it open (_BAR_DRAWN), so what is printed next starts a line of its own."""
	global _BAR_DRAWN
	if _BAR_DRAWN:
		print()
		_BAR_DRAWN = False

# How often a progress line (the listing's, the removal's) draws a frame while its work goes on: 9.73's and the listing's
# interval; twice a second is live to the eye, and a line each is nothing to a terminal or a log.
_LINE_INTERVAL = 0.5

def _show_listing(path, seconds, files, links, folders, size, rate_limiter=None):
	"""Draw a frame of the listing's progress line (get_file_list_serial's, and the -pfl listing's loop): path's last 50
	characters, the seconds, then what is listed so far (counts; each left out while 0), with '| Overall: N Files' under -F
	where the listing paces itself. The line is left open (_BAR_DRAWN) for the next frame."""
	global _BAR_DRAWN
	suffix = ''
	if files:
		suffix += f'Files: {format_bytes(files,use_1024_bytes=False,to_str=True)} '
	if links:
		suffix += f'Links: {format_bytes(links,use_1024_bytes=False,to_str=True)} '
	if folders:
		suffix += f'Folders: {format_bytes(folders,use_1024_bytes=False,to_str=True)} '
	if size:
		suffix += f'Size: {format_bytes(size)}B '
	if rate_limiter:
		suffix += f'| Overall: {format_bytes(rate_limiter["count"],use_1024_bytes=False,to_str=True)} Files'
	# Marked before the draw, as the removal's frame (_RemoveProgress.show).
	_BAR_DRAWN = True
	multiCMD.print_progress_bar(iteration=seconds, total=0, prefix=f'{path}'[-50:], suffix=suffix)

# A pool task's lines (_line in _run_task: eprint's, and those a task writes itself), for the parent to print as it takes the
# task's result (_settled): (stream, text), stream 'err' (stderr), 'out' (stdout) or 'note' (stdout, once a run).
_TASK_LINES = []
# How many lines a task keeps; past them it counts what it leaves out (_TASK_LINES_OVER), and the parent prints one line saying
# how many (the error list keeps every error, so the exit status and the run's last line are whole). The worst jobs measured
# (2026-11-23, 3.14, 32 workers, a tree of 100,000 unreadable files in 100 directories): a copy job 1,809 lines, a -pfl copy
# job 7,362 (690 KB), and a -rm -pfl job one line for each entry of its directory; 10,000 keeps every line of those, about
# 1 MB a task.
_TASK_LINES_MAX = 10000
_TASK_LINES_OVER = 0

# What a terminal acts on in a text it is shown: a file's name, a link's target, a disk's label can hold such characters.
_CONTROLS = re.compile('[\x00-\x08\x0b-\x1f\x7f-\x9f]')

def _controls_shown(text, controls=_CONTROLS):
	"""text with its control characters as \\xNN, as cp and rsync show a name's; line ends and tabs stay."""
	return controls.sub(lambda found: '\\x%02x' % ord(found.group()), text)

def eprint(*args, **kwargs):
	global ERRORS
	text = _controls_shown(kwargs.get('sep', ' ').join(map(str, args))) + kwargs.get('end', '\n')
	_line(text, kwargs.get('file'))
	stringRep = ' '.join(map(str,args))
	if ':' in stringRep:
		ERRORS.append(stringRep)

def _line(text, out=None, note=False):
	"""Write text (a line, its end included) to out (stderr; or stdout) as a line of its own: an error line off stdout's open
	progress line (_error_line), a stdout line once that line has ended (_end_line). note: a stdout line said once a run (a
	refusal's note, which each worker that meets the refusal says). In a pool task the line is kept for the parent, which
	prints it so as it takes the task's result (_settled): only the process that draws the progress line knows whether it is
	open (9.94 and 9.95 started a task's line with a line end, an empty line where none was open; 9.96's direct writes landed on
	a frame)."""
	global _TASK_LINES_OVER
	if out is None:
		out = sys.stderr
	if _IN_TASK and (out is sys.stderr or out is sys.stdout):
		if len(_TASK_LINES) < _TASK_LINES_MAX:
			_TASK_LINES.append(('note' if note else 'out' if out is sys.stdout else 'err', text))
		else:
			_TASK_LINES_OVER += 1
	elif out is not sys.stdout:
		_error_line(text, out)
	elif not note or ('note', text) not in _NOTED:
		if note:
			_NOTED.add(('note', text))
		# A stdout that fails (a full disk under > log) loses the line, as _error_line's stderr does, and raises nothing: the
		# parent prints a pool task's lines as it takes the task's result (_settled), where a raise was taken for the task's crash.
		try:
			_end_line()
			out.write(text)
			out.flush()
		except Exception:
			pass

def _task_lines():
	"""This task's lines (_line), with one saying how many it left out past _TASK_LINES_MAX."""
	lines = _TASK_LINES[:]
	if _TASK_LINES_OVER:
		lines.append(('err', f'... and {_TASK_LINES_OVER} more lines of this job, not shown (the error list at the end has '
			'every error)\n'))
	return lines

def _flush(*streams):
	"""Flush each of streams on its own: one that fails, or is None (stdout closed, >&-: Python's sys.stdout), does not skip the
	flush of the next, or a write after them (10.00 lost what stderr's buffer held where stdout's flush failed first)."""
	for stream in streams:
		with contextlib.suppress(Exception):
			stream.flush()

def _error_line(text, out=None):
	"""Write text (a line, its end included) to out (stderr), off stdout's open progress line (_bar_line_start), and clear the
	mark where that start ended stdout's line too (one file, or one terminal). hpcp's own stderr (_Stderr) raises nothing: a
	stderr that is full for a moment waits for room, and one that cannot be written has its descriptor pointed at stdout's file,
	where the line is written (_stderr_gone). Where stderr is not that stream (closed, 2>&-; or something put in its place) and
	its write fails, the line goes to stdout behind 'Error: Cannot print to stderr'."""
	global _BAR_DRAWN
	if out is None:
		out = sys.stderr
	start = _bar_line_start() if out is sys.stderr else ''
	# What stdout holds goes first: a redirected stdout is buffered, and an error printed past it lands mid-line (after a
	# progress bar's carriage return).
	_flush(sys.stdout)
	try:
		# One write, flushed: the line start and the line land together, and at once. 3.6 to 3.8 buffer a redirected stderr,
		# and a line left in its buffer lands later, after the bar frames drawn meanwhile and on the last one's line.
		out.write(start + text)
		out.flush()
		if start and _LINE_START[2]:
			_BAR_DRAWN = False
	except Exception as e:
		with contextlib.suppress(Exception):
			print(f"Error: Cannot print to stderr: {e}")
			print(text, end='')

def get_rc_from_error():
	global ERRORS
	global ERROR_TO_RETURNCODE_TABLE
	# The run's last line starts its own: a stop leaves a progress line open (a copy's bar, -rwloff's, a removal's or the
	# listing's), and its report went to stderr, another file.
	_end_line()
	if not ERRORS or len(ERRORS) == 0:
		print('Done.')
		rc = 0
	else:
		# Unknown errors must fail too; only explicitly registered warnings are 0.
		rc = max((ERROR_TO_RETURNCODE_TABLE.get(error.partition(':')[0], 128) for error in ERRORS), default=0)
		print(f'Error occurred: {ERRORS}, return code: {rc}.')
	ERRORS.clear()
	return rc

def _is_failure(error):
	"""True for a recorded error whose prefix has a non-zero return code (unregistered ones count: 128)."""
	return ERROR_TO_RETURNCODE_TABLE.get(error.partition(':')[0], 128) != 0

def _validate_paths(src, dests):
	"""Validate path lengths (4096 char limit). Returns filtered dest list, or None if invalid."""
	if len(src) > 4096:
		eprint(f'Source path length error: {src} is too long')
		return None
	valid = []
	for d in dests:
		if len(d) > 4096:
			eprint(f'Destination path length error: {d} is too long')
		else:
			valid.append(d)
	if not valid:
		eprint(f'All destination paths are too long: Skipping {src}')
		return None
	return valid

def _print_operation_summary(apb, elapsed, unit='file', show_bandwidth=False):
	print(f"\nTime taken:             {elapsed:0.4f} seconds")
	if elapsed <= 0:
		return  # no speeds where the clock has not moved (Windows's ticked every 15.6 ms before Python 3.13)
	print(f"Average speed:          {format_bytes(apb.size_counter / elapsed)}B/s")
	print(f"                        {apb.item_counter / elapsed:.2f} {unit}/s")
	if show_bandwidth:
		print(f"Average bandwidth:      {format_bytes(apb.size_counter / elapsed * 8,use_1024_bytes=False)}bps")

class Adaptive_Progress_Bar:
	def __init__(self, total_count = 0, total_size = 0,refresh_interval = 0.1,last_num_job_for_stats = 10,custom_prefix = None,
			  custom_suffix = None,process_word = 'Processed', suppress_all_output = False,bytes_rate_limit = 0,files_rate_limit = 0):
		self.total_count = total_count
		self.total_size = total_size
		self.refresh_interval = refresh_interval
		self.item_counter = 0
		self.size_counter = 0
		self.scheduled_jobs = 0
		self.stop_flag = suppress_all_output
		self.process_word = process_word
		self.start_time = time.monotonic()
		self.last_n_jobs = deque(maxlen=last_num_job_for_stats)
		self.custom_prefix = custom_prefix
		self.custom_suffix = custom_suffix
		self.last_call_args = None
		self.quiet = suppress_all_output
		self.bytes_rate_limit = bytes_rate_limit
		self.files_rate_limit = files_rate_limit
		self.last_frame = float('-inf')  # when rate_limit last drew a frame: the first call draws one
	def print_progress_thread(self):
		while not self.stop_flag:
			# sleep for refresh_interval
			time.sleep(self.refresh_interval)
			self.print_progress()
	def print_progress(self):
		if self.quiet:
			return
		if self.total_count == self.total_size == self.item_counter == self.size_counter == 0:
			return
		if self.total_count > 0 and self.item_counter >= self.total_count:
			self.stop_flag = True
		# job: (num_files, cpSize, cpTime, files_per_job)
		if not self.custom_prefix and not self.custom_suffix:
			job_count = len(self.last_n_jobs)
			if job_count > 0:
				last_n_files_sum, last_n_size_sum, last_n_time_sum , files_per_job_sum= [sum(x) for x in zip(*self.last_n_jobs)]
				files_per_job = files_per_job_sum / job_count
				last_n_time = last_n_time_sum / job_count
				last_n_file_speed = last_n_files_sum / last_n_time if last_n_time_sum > 0 else 0
				last_n_size_speed = last_n_size_sum / last_n_time if last_n_time_sum > 0 else 0
			total_time = time.monotonic() - self.start_time
			# No speed where the clock has not moved since the bar began (Windows's ticked every 15.6 ms before Python 3.13: a
			# serial copy's first small file divided by zero, and the copy ended with a traceback).
			total_file_speed = self.item_counter / total_time if total_time > 0 else 0
			total_size_speed = self.size_counter / total_time if total_time > 0 else 0
			if total_file_speed:
				remaining_time = (self.total_count - self.item_counter) / total_file_speed
			elif total_size_speed:
				remaining_time = (self.total_size - self.size_counter) / total_size_speed
			else:
				remaining_time = '∞'
		if self.custom_prefix:
			prefix = self.custom_prefix
		else:
			prefix = f'{format_bytes(self.item_counter,use_1024_bytes=False,to_str=True)}F ({format_bytes(self.size_counter)}B) {self.process_word} |'
			#if self.scheduled_jobs:
			prefix += f' {self.scheduled_jobs} Scheduled'
			if job_count > 0:
				prefix += f' {files_per_job:0>3.1f} F/Job '
		if self.custom_suffix:
			suffix = self.custom_suffix
		else:
			suffix = f'{format_bytes(total_size_speed)}B/s {format_bytes(total_file_speed,use_1024_bytes=False,to_str=True)}F/s |'
			if self.bytes_rate_limit > 0 or self.files_rate_limit > 0:
				if self.bytes_rate_limit > 0:
					suffix += f' {format_bytes(self.bytes_rate_limit)}B/s Limit |'
				if self.files_rate_limit > 0:
					suffix += f' {format_bytes(self.files_rate_limit,use_1024_bytes=False,to_str=True)}F/s Limit |'
			elif job_count > 0:
				suffix += f' {last_n_time:.1f}s: {format_bytes(last_n_size_speed)}B/s {format_bytes(last_n_file_speed,use_1024_bytes=False,to_str=True)}F/s |'
			suffix += f' {format_time(remaining_time)}'
		callArgs = (self.item_counter, self.total_count, prefix, suffix)
		if callArgs != self.last_call_args:
			global _BAR_DRAWN
			self.last_call_args = callArgs
			multiCMD.print_progress_bar(*callArgs)
			# The frame leaves its line open for the next error line to start off, but the frame at the total ends it
			# (print_progress_bar's newline).
			_BAR_DRAWN = not (self.total_count > 0 and self.item_counter == self.total_count)
	def stop(self):
		global _BAR_DRAWN
		self.stop_flag = True
		_BAR_DRAWN = False
	def update(self, num_files, cpSize, cpTime= 0 , files_per_job=1):
		self.item_counter += num_files
		self.size_counter += cpSize
		self.last_n_jobs.append((num_files, cpSize, cpTime, files_per_job))
	def under_rate_limit(self):
		if self.total_count == self.item_counter:
			return True
		if not self.bytes_rate_limit and not self.files_rate_limit:
			return True
		duration = time.monotonic() - self.start_time
		if self.bytes_rate_limit > 0:
			estimated_max_current_copy_size = self.bytes_rate_limit * duration
			if self.size_counter > estimated_max_current_copy_size:
				return False
		if self.files_rate_limit > 0:
			estimated_max_current_copy_files = self.files_rate_limit * duration
			if self.item_counter > estimated_max_current_copy_files:
				return False
		return True
	def rate_limit(self):
		# A serial loop calls this after every file: a frame at most every refresh_interval (what a terminal shows anyway), and
		# always the one at the total, which ends the bar's line. Drawing one a file cost about a third of a serial rerun's
		# instructions a file.
		now = time.monotonic()
		if now - self.last_frame >= self.refresh_interval or (self.total_count > 0 and self.item_counter >= self.total_count):
			self.last_frame = now
			self.print_progress()
		while not self.under_rate_limit():
			# sleep for 0.1 seconds
			time.sleep(self.refresh_interval)
			self.print_progress()


_binPaths = {}
_badOverrides = {}  # tool name -> the <TOOL>_PATH value check_path ignored
def _bin(program_name):
	"""The program hpcp starts for a tool, through the command runner too: its <TOOL>_PATH override if that is an
	executable, else the one found on PATH, else the bare name (which then fails as a missing command does). A tool
	hpcp did not look up at import is looked up now."""
	if program_name not in _binPaths:
		check_path(program_name)
	return _binPaths.get(program_name, program_name)

def _warn_bad_overrides():
	"""Name, once at the start of a run, every <TOOL>_PATH that is no executable and is ignored: also cp's, which runs
	in the workers, and a tool's that is missing everywhere."""
	for program_name, override in sorted(_badOverrides.items()):
		print(f"Warning: {program_name.upper()}_PATH={override} is not an executable file; using {program_name} from PATH.", file=sys.stderr)

@functools.lru_cache(maxsize=None)
def check_path(program_name):
	"""True when program_name is found, and _binPaths then holds the program to start: its <TOOL>_PATH override (a
	path, or a bare command name as which() takes it), else the one on PATH."""
	override = os.environ.get(program_name.upper() + '_PATH')
	if override:
		# Recorded, not printed: importing hpcp prints nothing. main() names it at the start of a run
		# (_warn_bad_overrides).
		# Every start of the tool uses it, so a stray variable that names an executable file,
		# MOUNT_PATH=/usr/bin/true, makes hpcp run that file as mount.
		resolved = shutil.which(override)
		if resolved is None:
			_badOverrides[program_name] = override
		override = resolved
	program_path = override or shutil.which(program_name)
	if program_path:
		_binPaths[program_name] = program_path
		return True
	return False

_binCalled = {'lsblk', 'losetup', 'sgdisk', 'blkid', 'umount', 'mount','dd','cp', 'xcopy',
			  'truncate', 'df', 'partx', 'fsutil', 'mkfs.ext4', 'mkfs.hfs',
			  'mkfs', 'mkfs.btrfs', 'mkfs.xfs', 'mkfs.f2fs', 'mkfs.ntfs', 'mkfs.vfat', 'mkfs.exfat', 'mkfs.hfsplus',
			  'mkudffs', 'mkfs.jfs', 'mkfs.reiserfs', 'newfs', 'mkfs.bfs', 'mkfs.minix', 'mkswap',
			  'e2fsck', 'btrfs', 'xfs_repair', 'xfs_info', 'fsck.f2fs', 'dump.f2fs', 'ntfsfix', 'ntfsinfo',
			  'fsck.fat', 'fsck.exfat', 'dump.exfat', 'fsck.hfsplus',
			  'fsck.hfs', 'fsck.jfs', 'fsck.reiserfs', 'fsck.ufs', 'fsck.minix',
			  'tune2fs', 'dumpe2fs', 'xfs_admin', 'exfatlabel', 'udflabel', 'udfinfo', 'jfs_tune',
			  'reiserfstune', 'debugreiserfs', 'swaplabel', 'udevadm', 'e2label', 'fatlabel', 'ntfslabel', 'btrfstune', 'f2fslabel'}
[check_path(program) for program in _binCalled]

# The environment of a command whose output hpcp parses or matches against text. Tools translate section names
# and messages (xfs_info in pl_PL prints metadane/dane/nazwy, mke2fs its 'Invalid filesystem option set'), and
# hpcp looks for the English ones. multiCMD sets it for that command alone: it never reaches another command,
# and the user's locale stays for every command whose output is shown or not read.
_C_LOCALE = {'LC_ALL': 'C'}

def _print_or_drop(*lines):
	"""Print the lines, or nothing where stdout cannot take them (its reader has quit): this never raises. For the cleanup,
	whose steps must not end at a print."""
	try:
		print('\n'.join(lines))
	except Exception:
		pass

def run_command_in_multicmd_with_path_check(command, timeout=...,max_threads=1,quiet=False,strict=False,extra_env=None,pass_fds=(),show_errors=None):
	"""run_commands_in_multicmd_with_path_check for one command: its stdout lines."""
	return run_commands_in_multicmd_with_path_check([command], timeout=timeout, max_threads=max_threads, quiet=quiet, strict=strict, extra_env=extra_env, pass_fds=pass_fds, show_errors=show_errors)[0]

def run_commands_in_multicmd_with_path_check(commands, timeout=...,max_threads=1,quiet=False,strict=False,extra_env=None,pass_fds=(),show_errors=None):
	"""
	Run commands (lists, or strings split on whitespace) with multiCMD, each tool as _bin finds it.

	A missing tool, a timeout (COMMAND_TIMEOUT unless timeout is given) and a non-zero exit are recorded in ERRORS
	(the exit code) and printed unless quiet (a missing tool always is); e2fsck's exit 1-3 is a success. show_errors=True
	(the cleanup's) prints them whatever quiet says, and with quiet it also prints, once the command has ended, what a command
	that did not end 0 wrote to stdout (e2fsck's 1-3 too: what it repaired), so quiet hides only what a command that ended 0
	printed. strict raises on each of them. extra_env: variables set for these commands only, on top of the inherited ones (a
	None value removes one); pass _C_LOCALE for a tool whose output is parsed. pass_fds: descriptors the commands inherit, at the same
	numbers (multiCMD 1.59, as subprocess's pass_fds).

	Returns:
		list: The stdout lines of each command.
	"""
	if timeout is ...:
		timeout = COMMAND_TIMEOUT
	newCommands = []
	tools = []
	for command in commands:
		command = command.split() if isinstance(command, str) else list(command)
		if not command:
			eprint("Command is empty: The input command is empty")
			continue
		tool = str(command[0])
		if tool not in _binPaths and not check_path(tool):
			eprint(f"Command not found: Command '{tool}' not found. Please consider installing it then retry.")
			if strict:
				raise RuntimeError(f"Command not found: Command '{tool}' not found. Please consider installing it then retry.")
		# judged as the tool the caller named: an override may be a program of any other name
		tools.append(os.path.basename(tool))
		newCommands.append([_bin(tool)] + command[1:])
	tasks = multiCMD.run_commands(newCommands, timeout=timeout, max_threads=max_threads, quiet=quiet, return_object=True, extra_env=extra_env, pass_fds=pass_fds)
	for tool, task in zip(tools, tasks):
		if quiet and show_errors and task.returncode != 0 and task.stdout:
			command = task.command if isinstance(task.command, str) else ' '.join(map(str, task.command))
			_print_or_drop(f"{command} ended {task.returncode} and printed:", *task.stdout)
		# multiCMD appends 'Timeout!' and then sends SIGINT, so whatever the tool prints while dying lands after it
		if task.returncode == 124 and any(line.strip() == 'Timeout!' for line in task.stderr):
			error = f"Command timeout: Command '{task.command}' timed out after {timeout} seconds."
		# e2fsck encodes "errors corrected" as bits 0 and 1 (exit 1, 2, or 3): a live clone's journal replay is exit 1,
		# a success, not a failed delayed UUID rewrite
		elif task.returncode != 0 and not (tool == 'e2fsck' and task.returncode in (1, 2, 3)):
			# What the tool said is the reason (a full disk, a permission): the last lines, as a tool may print a lot.
			said = ' '.join(line.strip() for line in task.stderr[-3:] if line.strip())
			error = f"Task return code error: Command '{task.command}' failed with return code {task.returncode}" + (f": {said}" if said else '.')
		else:
			continue
		if show_errors if show_errors is not None else not quiet:
			eprint(error)
		else:
			ERRORS.append(error)
		if strict:
			raise RuntimeError(error)
	return [task.stdout for task in tasks]

def get_free_space_bytes(path):
	try:
		st = os.statvfs(path)
	except OSError:
		# missing, or below a directory the runner cannot search (EACCES) or a file (ENOTDIR): the nearest parent that
		# answers, as 9.86 asked; the copy then meets the real error and reports it as a failed copy
		st = os.statvfs(get_last_existing_parent(path))
	return st.f_bavail * st.f_frsize  # available blocks * fragment size

# How long `cp --version` (and the held-file probe, _held_route) may stay silent: it answers in milliseconds, and one that
# hangs this long under a host's load gets asked again at the next call (cp_supports_sparse).
_CP_ASK_TIMEOUT = 10

# multiCMD's codes for a command that did not end by itself: timed out (124), handed nothing to run (125), could not start
# (126, 127), killed (137, -1). cp gave no answer then.
_NO_ANSWER = frozenset((124, 125, 126, 127, 137, -1))

_SPARSE = [None, False]  # (pid, cp_supports_sparse's answer): kept once cp answered, per process, as _HELD

def cp_supports_sparse():
	"""Whether the cp the copy runs (CP_PATH, else `cp` from PATH) accepts --sparse (GNU coreutils does, BSD / macOS cp does
	not): True or False once `cp --version` ended by itself (exit 0: by its text; any other exit: not GNU), kept for the
	process; None when it gave no answer (it timed out or could not start), and the next call asks again. 9.86 kept a
	timeout's False for the process's life (an lru_cache, which a forked worker also inherited)."""
	if os.name != 'posix':
		return False
	pid = os.getpid()
	if _SPARSE[0] != pid:
		try:
			task = multiCMD.run_commands([[_bin('cp'), '--version']], timeout=_CP_ASK_TIMEOUT, quiet=True, return_object=True,
				extra_env=_C_LOCALE)[0]
		except Exception:
			return None
		if task.returncode in _NO_ANSWER:
			return None
		_SPARSE[:] = [pid, task.returncode == 0 and 'GNU' in '\n'.join(task.stdout)]
	return _SPARSE[1]

def _allocated_size(st):
	"""The bytes a file takes on its disk, from its stat: its apparent size where the platform gives no other."""
	# stat_result is a tuple: `'st_blocks' in st` would compare against field values, not names
	if hasattr(st, 'st_rsize'):
		return st.st_rsize
	if hasattr(st, 'st_blocks'):
		return st.st_blocks * 512
	return st.st_size

def get_file_size(path, dir_fd=None):
	"""
	Get the on-disk (allocated) size of a file, falling back to the apparent size.
	Use os.path.getsize() where the apparent size is needed, e.g. for content comparison.
	dir_fd: path is a name relative to that directory's descriptor.
	"""
	how = {} if dir_fd is None else {'dir_fd': dir_fd}
	try:
		realSize = _allocated_size(os.stat(path, follow_symlinks=False, **how))
	except Exception:
		try:
			realSize = os.stat(path, **how).st_size
		except Exception:
			realSize = 0
	return realSize

# The steps a filesystem keeps a modification time in, coarsest first: vfat 2 s, ext3 and HFS+ 1 s, exFAT 10 ms, 1 ms, UDF
# 1 us, NTFS and SMB 100 ns, ext4, xfs and btrfs 1 ns (each as a copy onto it reads back).
_MTIME_STEPS_NS = (2 * 10**9, 10**9, 10**7, 10**6, 10**3, 100, 1)

# vfat keeps no time before 1980-01-01 (FAT dates start there): a copy of an older file lands at or after it.
_FAT_TIME_FLOOR_NS = 315532800 * 10**9

def _mtime_step_ns(mtime_ns):
	"""The step a modification time (integer nanoseconds) was kept in, guessed as the coarsest of _MTIME_STEPS_NS that divides
	it. A finer time that divides by a coarser step by chance (1 NTFS time in 10,000 divides by 1 ms) only widens the
	tolerance. Integers, as a float near 1.7e9 s carries about 2.4e-7 s of noise and can show no step finer than 1 s."""
	for step in _MTIME_STEPS_NS:
		if mtime_ns % step == 0:
			return step
	return 1

def _mtimes_agree(first_ns, second_ns):
	"""Two modification times (integer nanoseconds, st_mtime_ns) are one as a copy keeps them: a filesystem truncates or
	rounds a time to its step, so a copy's time lies less than one step of the coarser time away (_mtime_step_ns). And a
	time set through float seconds (os.utime with st_mtime, as many Python tools do) lands within half a float step of
	where it was, so one float step at that time is the least difference: 238 ns from 2004 to 2038."""
	if first_ns == second_ns:
		return True  # what a rerun meets on nearly every file: no step to work out
	float_step_ns = 2.0 ** (math.frexp(max(abs(first_ns), abs(second_ns)) / 1e9)[1] - 53) * 1e9
	return abs(first_ns - second_ns) <= max(_mtime_step_ns(first_ns), _mtime_step_ns(second_ns), float_step_ns)

def _one_time(source_ns, landing_ns, landing, dev):
	"""Whether a landing (on the filesystem dev) has its source's time, so that the end of the two contents may speak for the rest.
	Times that agree (_mtimes_agree) a second or more apart are one time on a FAT alone, which keeps every other second. Elsewhere either
	has another reason (a copy that went through a FAT or a zip, or a source written anew a second later), and only the contents,
	read in full, say which."""
	apart = abs(source_ns - landing_ns)
	return not apart or _mtimes_agree(source_ns, landing_ns) and (apart < 10**9 or
		apart < 2 * 10**9 and _keeps_even_seconds_only(landing, dev))

def _time_stored_as(stored_ns, wanted_ns):
	"""Whether a destination that reads back stored_ns holds wanted_ns as well as it can: within the step it keeps (its own
	time's, _mtime_step_ns) or one float step (_mtimes_agree). Not within the wanted time's step: a source time on an even
	second (vfat's) is no reason to leave a finer destination's time 1.5 s off it."""
	if stored_ns == wanted_ns:
		return True  # what a rerun meets on nearly every directory: no step to work out
	float_step_ns = 2.0 ** (math.frexp(max(abs(stored_ns), abs(wanted_ns)) / 1e9)[1] - 53) * 1e9
	return abs(stored_ns - wanted_ns) <= max(_mtime_step_ns(stored_ns), float_step_ns)

def get_last_existing_parent(path):
	"""
	Get the last existing parent directory of the given path.

	Args:
		path (str): The path to check.

	Returns:
		str: The last existing parent directory.
	"""
	current_path = os.path.realpath(path)
	while not os.path.exists(current_path):
		parent_path = os.path.dirname(current_path)
		if current_path == parent_path:
			return ''
		current_path = parent_path
	return current_path

def get_fs_type_from_path(path):
	"""
	Get the filesystem type of the given path.

	Args:
		path (str): The path to check.

	Returns:
		str: The filesystem type of the path (its nearest existing parent's where it does not exist), '' where it cannot be
		read (_fs_type says why).
	"""
	return _fs_type(path)[0]

def _fs_type(path):
	"""(the filesystem type of path, or of its nearest existing parent where it does not exist yet, None), or ('', why) where
	it cannot be read. Linux and the BSDs: df -PT's second column; macOS: statfs's f_fstypename (its df takes -T as a list of
	types to show, and printed nothing: apfs, msdos, exfat, nfs, smbfs ...); Windows: fsutil."""
	try:
		if not os.path.exists(path):
			path = get_last_existing_parent(path)
			if not path:
				return '', 'no part of its path exists'
		if os.name == 'nt':
			drive, _ = os.path.splitdrive(os.path.abspath(path))
			for line in run_command_in_multicmd_with_path_check(["fsutil", "fsinfo", "volumeinfo", drive], quiet=True):
				if 'File System Name' in line:
					return line.partition(':')[-1].strip(), None
			return '', 'fsutil named no file system'
		if sys.platform == 'darwin':
			return _statfs_type(path), None
		lines = run_command_in_multicmd_with_path_check(["df", "-PT", path], quiet=True, extra_env=_C_LOCALE)
		fields = lines[-1].split() if lines else []
		if len(fields) < 2:
			return '', 'df -PT printed no type'
		return fields[1], None
	except Exception as e:
		return '', _why(e) or type(e).__name__

def _statfs_type(path):
	"""macOS: the f_fstypename of statfs(path). The struct is the 64-bit-inode one (statfs$INODE64 on x86_64, statfs on arm64,
	where it is the only one): f_fstypename is 16 bytes at offset 72 (sys/mount.h: uint32 bsize, int32 iosize, five uint64
	counts, fsid_t, uid_t owner, uint32 type, flags and fssubtype), in a struct of 2,168 bytes."""
	import ctypes
	buffer = ctypes.create_string_buffer(4096)
	for name in ('statfs$INODE64', 'statfs'):
		try:
			function = _libc_fn(name, [ctypes.c_char_p, ctypes.c_void_p], ctypes.c_int)
			break
		except OSError:
			continue
	else:
		raise OSError(errno.ENOTSUP, 'statfs is not available here')
	if function(os.fsencode(path), buffer) != 0:
		raise _libc_error()
	return buffer.raw[72:88].split(b'\0', 1)[0].decode('ascii', 'replace')

def _path_words(paths):
	"""The paths these words name (one str or path-like object is one word), each as it is written, as cp, mv and rm take theirs:
	the shell has expanded what was typed, and any name can hold '*', '?' or '[' or begin with '~'."""
	return [_one_root(os.fspath(path)) for path in ([paths] if isinstance(paths, (str, os.PathLike)) else paths or ())]

def _one_root(path):
	"""path with one '/' where it begins with more ("$ROOT/data" with ROOT=/): Python keeps two (os.path.abspath, normpath), and what is
	below //data would be no path below /data."""
	return '/' + path.lstrip('/') if os.name == 'posix' and path.startswith('//') else path

def _expandable(path):
	"""Whether a shell may read path, unquoted, as a pattern or a home directory: hpcp takes it as it is written, and says so where
	nothing has that name."""
	return path.startswith('~') or glob.has_magic(path)

def _expand_hint(path):
	"""What an error adds that says path is not there."""
	return " (hpcp expands no pattern and no '~': the shell does, outside quotes)" if _expandable(path) else ''

def _named_sources(src_path, may_name_destination):
	"""(the sources, the last word when it is held back). One that is not there keeps its name: verify_src_path reports it, as it
	does a list entry. may_name_destination: the last of several may be the destination (get_dest_from_path), which need not
	exist, so a last word that is not there is held back until that is known."""
	named = _path_words(src_path)
	held = named.pop() if may_name_destination and len(named) > 1 and not os.path.lexists(named[-1]) else None
	return named, held

# What a person, a shell or a service manager stops a run with. Each turns into the cleanup path of Ctrl-C (_stop).
_STOP_NAMES = ('SIGINT', 'SIGTERM', 'SIGHUP')
# hpcp's own signal: a worker's parent-death watch sends it to the worker's main thread (neither hpcp nor multiCMD uses it).
_WATCH_SIGNAL = getattr(signal, 'SIGUSR2', None)
# The stops and the watch's signal: blocked while a pool's worker is started and until it has set itself up (_pool.submit,
# _init_worker), and while a directory is asked about a name (_ask_names).
_STOPS = [getattr(signal, name) for name in _STOP_NAMES + ('SIGUSR2',) if hasattr(signal, name)]
# The signal that stopped this process, once one did (_stop), and that process: a worker forked after it has both.
_STOPPED = None
_STOPPED_PID = None
# True in a worker while it runs a task (_run_task): a stop then ends the task by its cleanup path, else the worker at once.
_IN_TASK = False
# True in a worker from the moment its task's result is made (_run_task) until it starts its next job: a stop is then only
# recorded, unless the worker is fetching that job (_stop, _fetching).
_RESULT_OUT = False
# The process that runs main(): a stop there runs the cleanup path; any other process with _stop is a pool worker (forked
# with it, or set up with it, _init_worker), where a stop outside a task ends the worker.
_MAIN_PID = None
# True once this process is ending (_end_by): a stop then changes nothing.
_ENDING = False
# Twice multiCMD's longest stop of a command (0.01 s, up to 1 s, SIGKILL, up to 1 s more): the watch's grace before os._exit;
# after a stop, how long a pool's worker between tasks may take to end before it is killed (_pool); and how long a pool may
# stay silent after one of its workers died before the run ends (_pool.watch).
_WATCH_GRACE = 4
# Pool regions this process is in (_pool, _looked_at). Inside one the parent's _stop only records its stop, and the region's
# loop acts on it within 1 s (_check_stop): raised anywhere in there, its KeyboardInterrupt could leave a lock of Python's
# pool code held (concurrent.futures.wait's), and the pool's shutdown would wait on it for good.
_DEFER = 0
# True while the parent runs clean_up(): a stop there, the first too, is only recorded, and the run ends by it once the
# cleanup has finished (main's _end_now; a -dd partition's nested hpcp() acts on it when it returns, _check_stop). Not a pool
# region: the cleanup runs its commands in the parent.
_CLEANING = False
# The parent has acted on its stop (_check_stop raised for it, or hpcp() took its KeyboardInterrupt). Not set where _stop
# raises: Python drops a KeyboardInterrupt raised in a weakref callback or a __del__, and the next check acts on it then.
_STOP_ACTED = False
# The parent has said once that it is cleaning up first, on the first stop that lands in the cleanup or a later one (_say_stopping).
_STOP_NOTED = False
# A pool, or _looked_at's threads, was left with something of it still running or stuck: main() ends by os._exit, not by the
# interpreter's exit, which joins Python's pool threads.
_ABANDONED = False
# The pools left so, kept for the process's life: Python 3.6 wakes a collected pool's manager thread by a write into its
# result queue, under a lock a killed worker may hold, and the parent would wait on it for good.
_LEFT = []
# A future of the pool in use failed with BrokenProcessPool (_task_result): that pool ends the bounded way (_pool).
_POOL_BROKEN = False
# The lines of the results the loop of the pool in use took without printing them (_settled without report: the step after
# the loop meets and reports again what those jobs could not do), for the pool's exit to print where the loop ends otherwise
# (a stop, a failure), which skips that step. A list a pool region (_pool), None outside one.
_HELD_LINES = None
# In a pool's worker: the pool's slots, (lock, a (pid, in a task) pair for each worker it can start), and the index of this
# worker's state there (_claim_slot); None without one. The parent reads the states after a stop (_pool).
_SLOTS = None
_MY_SLOT = None

def _end_by(signum):
	"""End this process by signum with its default action, as a process that never handled it would end. From its first
	line every stop is ignored (_ENDING): in a worker, one landing in the flush would raise SystemExit out of its ending
	(_stop), and the pool's worker loop would keep it (a Ctrl-C, its pass-on and the pool's own SIGTERM come close together)."""
	global _ENDING
	_ENDING = True
	_flush(sys.stdout, sys.stderr)
	# Blocked here while the action changes: a stop landing inside signal.signal, between Python's check for pending ones and
	# the switch (a worker gets a Ctrl-C twice, from the terminal and passed on by the pool), would find the default action
	# already Python's, which prints 'Signal 2 ignored due to race condition' with a traceback (3.10+; 3.6 to 3.9 raise
	# TypeError out of here). Blocked, it waits, and the default action ends the process once it is let in.
	held = _block_stops()
	signal.signal(signum, signal.SIG_DFL)
	os.kill(os.getpid(), signum)
	if held is not None:
		signal.pthread_sigmask(signal.SIG_UNBLOCK, [signum])
	# A default action that does not end the process (none of ours): end anyway.
	os._exit(128 + signum)

def _say_stopping():
	"""The parent's one line, once, for a stop it does not act on at once (the cleanup finishes first). One write, never
	print: a handler printing while the main thread prints raises 'reentrant call'."""
	global _STOP_NOTED
	if os.getpid() == _MAIN_PID and not _STOP_NOTED:
		_STOP_NOTED = True
		_say('Stopping: cleaning up first (cp stopped, temporary files removed, images unmounted); Ctrl-\\ ends hpcp now, '
			'which may leave them')

def _stop(signum, frame):
	"""The handler for every stop a process can catch: the first raises KeyboardInterrupt, so multiCMD stops cp (in a process
	group of its own, which no group signal reaches) and every finally runs (a temporary file is discarded, mounts are
	cleaned up); later ones return, so a second Ctrl-C cannot cut the cleanup halfway (the parent says so once, naming
	Ctrl-\\). The stop is passed on to this process's pool workers, which a signal to this process alone (kill PID, timeout)
	never reaches. A pool worker between tasks has nothing to clean up and ends at once. In the parent inside a pool region
	(_DEFER) the first stop is only recorded: the region's loop raises it (_check_stop); in the cleanup (_CLEANING) too, and the
	run ends by it once the cleanup is done (a -dd partition's nested run: when it returns, _check_stop), after one line saying
	so (_say_stopping). A file hpcp makes is held by C before this can run (_create), so a stop that raises there leaves
	nothing the caller's cleanup cannot find."""
	global _STOPPED, _STOPPED_PID
	if _ENDING:
		return
	if _RESULT_OUT and not _fetching(frame):
		# A pool worker whose task's result is made, until it fetches its next job: only recorded, so the result goes back to
		# the parent whole, with the task's lines. Ended there, the worker lost them (a stop between the task's last check and
		# its return), or cut the result's message in the pipe, on which the parent's pool then waited for good. It ends at
		# its next job's start (_run_task) or at the next stop, which finds it fetching (a pool's exit passes its stop on again).
		if _STOPPED_PID != os.getpid():
			_STOPPED, _STOPPED_PID = signum, os.getpid()
		return
	if not _IN_TASK and os.getpid() != _MAIN_PID:
		if _STOPPED_PID == os.getpid():
			if _in_message_read(frame):
				return  # reading the rest of a job, as below
			# Stopped already, outside a task: on its way out (_run_task's _end_by, whose first lines a stop raising here would
			# cut, and the pool's loop would keep the worker, idle for good), or kept by the pool's loop. Either way it ends here.
			_end_by(_STOPPED)
			return
		# A pool worker outside a task (idle, starting, between tasks): nothing to clean up, and any stop ends it. Kept, it
		# would wait in the pool's queue for good, and the pool's shutdown with it. SystemExit unwinds through the queue's
		# locks, letting go of the one it holds while it waits (killed holding it, the other workers could never read the
		# pool's shutdown), and multiprocessing ends a worker on it without a traceback. At a task's start or end, _run_task
		# ends the worker on it (_STOPPED). Every such stop raises inside a call the pool's worker loop makes: it can take one
		# for a task's error, or (3.7+) a result's, and go on. Elsewhere (starting before that loop; in its own lines or its
		# initializer's, where a raise around the initializer is printed as its failure, with a traceback; ending after it:
		# threading's shutdown, multiprocessing's exit work, where Python prints a raise as 'Exception ignored' with its
		# traceback) there is nothing of the pool's to let go of, and the worker ends at once, quietly (_in_pool_loop).
		if _STOPPED_PID != os.getpid():
			_STOPPED, _STOPPED_PID = signum, os.getpid()
		if _in_message_read(frame):
			# Part of a queued job is read (its length, or some of its bytes): a raise would leave the rest in the pipe for the
			# next worker, which reads it as a length and unpickles nothing ('EOFError: Ran out of input'), and an end here would
			# keep the queue's read lock. Recorded only: the read ends, the lock is let go, and _run_task ends the worker at the
			# job's start (a shutdown's None ends it in the pool's loop).
			return
		if not _in_pool_loop(frame):
			_end_by(_STOPPED)
		raise SystemExit(128 + signum)
	if _STOPPED_PID == os.getpid():
		_say_stopping()
		return
	_STOPPED, _STOPPED_PID = signum, os.getpid()
	_pass_stop_on(signum)
	if (_DEFER or _CLEANING) and os.getpid() == _MAIN_PID:
		if _CLEANING:
			_say_stopping()  # the cleanup may take minutes (an e2fsck): nothing else tells the operator it is being waited for
		return
	if _DROPPING and _in_dropping_call(frame):
		# Python would drop the raise, and 3.6 and 3.7 print it as 'Exception ignored' with its traceback. Recorded, it is acted
		# on all the same, as on 3.8+ (_check_stop, _run_task).
		return
	raise KeyboardInterrupt

def _dropping_codes():
	"""The code Python runs as an object of a run goes, where a raise is dropped: the weak containers' callbacks (a thread's,
	a pool worker's, an ABC cache's) and multiprocessing's finalizers; a __del__ is found by its name (_in_dropping_call).
	Only where Python prints a dropped raise: 3.6 and 3.7 have no sys.unraisablehook (_install_stops)."""
	if hasattr(sys, 'unraisablehook'):
		return frozenset()
	codes = set()
	for make in (weakref.WeakSet, weakref.WeakValueDictionary, weakref.WeakKeyDictionary):
		with contextlib.suppress(AttributeError):
			codes.add(make()._remove.__code__)
	codes.add(multiprocessing.util.Finalize.__call__.__code__)
	return frozenset(codes)

_DROPPING = _dropping_codes()

def _in_dropping_call(frame):
	"""Whether the code a stop interrupted (frame) runs inside a call whose raise Python drops (_dropping_codes)."""
	while frame is not None:
		if frame.f_code in _DROPPING or frame.f_code.co_name == '__del__':
			return True
		frame = frame.f_back
	return False

# The pool's worker loop (concurrent.futures.process._process_worker, Python 3.6 to 3.14): a worker's stop raises only inside
# the calls it makes (_stop). Unknown (a Python that renamed it), or no frame to look at: every stop raises, as in 9.86.
_POOL_LOOP = getattr(getattr(concurrent.futures.process, '_process_worker', None), '__code__', None)

def _in_pool_loop(frame):
	"""Whether the code a stop interrupted (frame) runs in a call the pool's worker loop makes (its queues' reads and writes,
	whose locks a raise lets go of, or a job). Not in the loop's own lines or in its initializer's (_pool_worker_start):
	nothing of the pool's is held there, and the loop takes a raise around its initializer for the initializer's failure
	('Exception in initializer', with a traceback). 10.03 raised there, for a stop handled on the initializer's first line
	(before its try) or in the loop as the initializer returns (Python 3.7 to 3.11 check for one there)."""
	if _POOL_LOOP is None or frame is None:
		return True
	if frame.f_code is _POOL_LOOP or frame.f_code is _pool_worker_start.__code__:
		return False
	while frame is not None:
		if frame.f_code is _POOL_LOOP:
			return True
		frame = frame.f_back
	return False

# The get of the pool's call queue (multiprocessing.queues.Queue.get, Python 3.6 to 3.14), where a worker fetches its next job.
# Unknown (a Python that renamed it), or no frame to look at: a stop is handled as in 9.97 (_RESULT_OUT is not looked at).
_FETCH_CODE = getattr(getattr(getattr(multiprocessing.queues, 'Queue', None), 'get', None), '__code__', None)

def _fetching(frame):
	"""Whether the code a stop interrupted (frame) runs inside the pool's call queue's get: a worker fetching its next job."""
	if _FETCH_CODE is None or frame is None:
		return True
	while frame is not None:
		if frame.f_code is _FETCH_CODE:
			return True
		frame = frame.f_back
	return False

def _connection_codes():
	"""The code objects of multiprocessing's Connection._recv_bytes and _recv (POSIX), or Nones where they are not there."""
	connection = getattr(sys.modules.get('multiprocessing.connection'), 'Connection', None)
	return tuple(getattr(getattr(connection, name, None), '__code__', None) for name in ('_recv_bytes', '_recv'))

_RECV_BYTES_CODE, _RECV_CODE = _connection_codes()

def _in_message_read(frame):
	"""Whether the code a stop interrupted (frame) is reading a message part of which it has read: inside
	Connection._recv_bytes once its length is read ('buf', then 'size' set), or inside its _recv once a read returned bytes
	('chunk' set: a stop is handled after the read returns, before they are counted). A stop that lands in the first read
	itself (the read is interrupted, and the handler runs inside it) has consumed nothing."""
	partial = False
	while frame is not None and _RECV_BYTES_CODE is not None:
		code = frame.f_code
		if code is _RECV_CODE:
			partial = partial or 'chunk' in frame.f_locals
		elif code is _RECV_BYTES_CODE:
			found = frame.f_locals
			return partial or 'buf' in found or 'size' in found
		frame = frame.f_back
	return False

def _say(text):
	"""text as a line of its own on stderr, in one write, after what stdout and stderr hold (a progress bar's line ends first; a
	print's lines that wait in stderr's buffer, as 3.6 to 3.8 keep them for a pipe or a file, come before it: 10.00 wrote it ahead
	of them). Where the signal that says it landed inside a write to stderr, that flush is refused (a reentrant call) and the
	line comes first, as in 10.00. On hpcp's own stderr (_Stderr) that cannot be written, _stderr_gone answers as it does for
	the stream, and the line is written again. Not written where stderr is closed (None)."""
	_flush(sys.stdout, sys.stderr)
	if sys.stderr is None:
		return  # closed (2>&-): descriptor 2 is os.devnull or, in a program that calls hpcp(), may be a file of its own
	data = ('\n' + text + '\n').encode(errors='backslashreplace')
	try:
		_write_whole(2, data)
	except OSError as e:
		# Only hpcp's own stderr: where the program put its own stream in its place, descriptor 2 is not ours to redirect.
		if isinstance(sys.stderr, _Stderr):
			_stderr_gone(2, e)
			with contextlib.suppress(OSError):
				_write_whole(2, data)

def _stderr_gone(fd, error):
	"""Stderr (descriptor fd) cannot be written, error (a reader that left, a full disk under 2> log): its answer, for every
	writer of it (_Stderr, _say). Where stdout has a descriptor: one note on it, and fd pointed at stdout's file, where the
	caller writes again what failed; where the note cannot be written there either, fd goes to os.devnull (stdout's own rule,
	which its next write meets). No descriptor (stdout closed, >&-: None; or a stand-in for it, redirect_stdout's): fd at
	os.devnull, and the note written to the stand-in where there is one. os.devnull is the descriptor the process keeps
	(_devnull), so a process at its descriptor limit points fd there too. Nothing is left for the last flush of stderr to fail
	on, and nothing is raised: the run ends with its own exit status. Raw (os.write, os.dup2): _say runs in a signal handler,
	where a print raises 'reentrant call'."""
	global _BAR_DRAWN
	out = sys.stdout
	_flush(out)
	line_end, _BAR_DRAWN = '\n' if _BAR_DRAWN else '', False
	reason = error.strerror or error
	target = None
	try:
		out_fd = out.fileno()
	except Exception:
		with contextlib.suppress(Exception):
			out.write(f'{line_end}hpcp: cannot write to stderr ({reason}): its lines are dropped from here on\n')
	else:
		with contextlib.suppress(OSError):
			_write_whole(out_fd, f'{line_end}hpcp: cannot write to stderr ({reason}): its lines go to stdout from here on\n'.encode(
				errors='backslashreplace'))
			target = out_fd
	# Stdout and stderr may be one file now, which _line_start answered (once per process) for two.
	_LINE_START[0] = None
	with contextlib.suppress(OSError):
		os.dup2(_devnull() if target is None else target, fd)

# This process's descriptor of os.devnull (_devnull), kept for its life; None until it is opened. A forked worker has its
# parent's, open in it as in the parent.
_DEVNULL = None

def _devnull():
	"""The descriptor of os.devnull this process keeps (_DEVNULL), opened at the first call: where a stream cannot be written
	its descriptor is pointed here (_stderr_gone, _Stdout._reader_gone), by dup2, which needs no new descriptor. Opened as the
	streams are wrapped (_escape_unencodable_stdout), when one is free: 10.00 opened it at that need, and a process at its
	descriptor limit kept the dead descriptor, where the stream's retried write raised. One descriptor a process that wraps its
	streams. OSError where it cannot be opened."""
	global _DEVNULL
	if _DEVNULL is None:
		_DEVNULL = os.open(os.devnull, os.O_WRONLY)
	return _DEVNULL

def _write_whole(fd, data):
	"""data written to descriptor fd whole, as _Stdout writes: a non-blocking fd that is full for a moment (EAGAIN) is made
	blocking, and a short count goes on with the rest. Another failure raises."""
	while data:
		try:
			data = data[os.write(fd, data):]
		except BlockingIOError:
			if not hasattr(os, 'set_blocking'):
				raise
			os.set_blocking(fd, True)

def _check_stop():
	"""In the process that runs main(): raise the KeyboardInterrupt of a stop _stop recorded and has not been acted on, once.
	Inside a pool region _stop only records it; and Python drops one raised in a weakref callback or a __del__ (every Python,
	3.6 to 3.14), where the run would go on, a move to its removal. Called by every pool loop's wait (_wait), and between
	the steps of a run (hpcp()): a cheap test, so it can be called often."""
	global _STOP_ACTED
	if _STOPPED_PID is not None and not _STOP_ACTED and _STOPPED_PID == os.getpid() == _MAIN_PID:
		_STOP_ACTED = True
		raise KeyboardInterrupt

def _pass_stop_on(signum):
	"""Send a stop to this process's pool workers, which a signal to this process alone (kill PID, timeout) never reaches."""
	for child in multiprocessing.active_children():
		try:
			os.kill(child.pid, signum if signum != _WATCH_SIGNAL else signal.SIGTERM)
		except OSError:
			pass

def _install_stops(signals=_STOP_NAMES):
	"""_stop for each of signals that this process was not started ignoring: nohup starts a run with SIGHUP ignored, a
	background job of a non-interactive sh with SIGINT ignored, and both must stay so, as Python itself keeps an ignored
	SIGINT. Only from the main thread (signal.signal). And (Python 3.8+) this process's own stop that Python drops, raised
	in a weakref callback or a __del__, is not reported as 'Exception ignored' with its traceback: it is acted on all the
	same (_check_stop, _run_task)."""
	for name in signals:
		signum = getattr(signal, name, None)
		if signum is not None and signal.getsignal(signum) is not signal.SIG_IGN:
			signal.signal(signum, _stop)
	hook = getattr(sys, 'unraisablehook', None)
	if hook is not None and getattr(hook, '__name__', '') != '_unraisable':
		def _unraisable(unraisable, default=hook):
			if not (isinstance(unraisable.exc_value, (KeyboardInterrupt, SystemExit)) and _STOPPED_PID == os.getpid()):
				default(unraisable)
		sys.unraisablehook = _unraisable

def _on_worker_start():
	# The process that started the pool: under forkserver (Python 3.14's default) and spawn the worker's own parent is the
	# fork server, which outlives it, so the main process is watched by its sentinel (Python 3.8+); else by getppid.
	main = getattr(multiprocessing, 'parent_process', lambda: None)()
	# The process that forked this worker (its _MAIN_PID, under fork): getppid now could already be init's, its parent gone
	# before it ran.
	parent = _MAIN_PID or os.getppid()
	def parent_alive():
		return main.is_alive() if main is not None else os.getppid() == parent
	_install_stops()
	watch = _WATCH_SIGNAL is not None and hasattr(signal, 'pthread_kill')
	if watch:
		# hpcp's own: always handled, so the watch below reaches the cleanup whatever the stops' dispositions are.
		signal.signal(_WATCH_SIGNAL, _stop)
	main_thread = threading.main_thread().ident
	def watch_parent():
		# every 0.5s, check if parent still exists
		while True:
			if not parent_alive():
				if watch:
					# The main thread stops its cp and discards its temporary file (_stop), then ends; the grace is for that.
					signal.pthread_kill(main_thread, _WATCH_SIGNAL)
					time.sleep(_WATCH_GRACE)
				os._exit(1)
			time.sleep(0.5)
	t = threading.Thread(target=watch_parent, daemon=True)
	t.start()

_worker_initialized = False
def _init_worker():
	"""Set this worker up, once: the stops and the parent watch (_on_worker_start), stdout, its slot (_claim_slot); then let
	the stops in. A pool worker starts with them blocked (_pool.submit blocks them while it may start one, and a fork server
	keeps the mask it started with for every worker it forks), so a stop that came meanwhile reaches hpcp's handler only now
	and ends the worker without a traceback (Python's own SIGINT handler raises one there under forkserver and spawn)."""
	global _worker_initialized, _BAR_DRAWN
	if not _worker_initialized:
		_on_worker_start()
		# A forked worker has the parent's mark of an open line (the frame it was drawing when the pool forked): the line is the
		# parent's, and a worker's note must not end it. A guard: no pool job ends a line today (_remove_listed_files's say() does,
		# but only on its rmdir path, which runs in the parent), and one that did would end the parent's.
		_BAR_DRAWN = False
		# A worker that did not fork from the parent (forkserver, the default from Python 3.14) has a new stdout.
		_escape_unencodable_stdout()
		_claim_slot()
		_worker_initialized = True
		_unblock_stops()

def _unblock_stops():
	"""Let this worker's stops in. One pending since its start runs _stop here, which ends the worker (outside a task it
	raises SystemExit): caught, so nothing raises out of a pool's initializer (concurrent.futures prints a traceback for one
	that raises) or out of multiprocessing's after-fork hook."""
	if hasattr(signal, 'pthread_sigmask'):
		try:
			signal.pthread_sigmask(signal.SIG_UNBLOCK, _STOPS)
		except (KeyboardInterrupt, SystemExit):
			_end_by(_STOPPED or signal.SIGTERM)

def _block_stops():
	"""Block the stops in this thread: the old mask, for _restore_stops; None where there is no pthread_sigmask (Windows)."""
	if hasattr(signal, 'pthread_sigmask'):
		return signal.pthread_sigmask(signal.SIG_BLOCK, _STOPS)
	return None

def _restore_stops(mask):
	if mask is not None:
		signal.pthread_sigmask(signal.SIG_SETMASK, mask)

def _claim_slot():
	"""Take this worker's (pid, in a task) pair in its pool's slots, the first free one. Under the slots' lock, taken within
	1 s (as _claim_space: far longer than a scan of them takes; a holder that died must not hang the worker). Without one
	(no slots, all taken, no lock) the worker runs on, and the parent counts it as always in a task: it is never killed."""
	global _MY_SLOT
	share = _SLOTS
	if share is None:
		return
	lock, slots = share
	if not lock.acquire(timeout=1):
		return
	try:
		for index in range(0, len(slots), 2):
			if slots[index] == 0:
				slots[index + 1] = 0
				slots[index] = os.getpid()
				_MY_SLOT = index + 1
				return
	finally:
		lock.release()

def _slot_state(in_task):
	"""Write this worker's state into its slot: one aligned 8-byte store, which the parent reads whole."""
	if _MY_SLOT is not None:
		_SLOTS[1][_MY_SLOT] = 1 if in_task else 0

def _pool_worker_start(slots, space_array, rate_share):
	"""A pool's initializer (Python 3.7+, every start method; 3.6 without fork, _initializer_36): the pool's slots and shares,
	then the worker's setup (_init_worker; under fork multiprocessing's after-fork hook has run it already, with the slots it
	inherited). A stop from here on, on its first line too (_in_pool_loop), ends the worker; nothing raises out of an
	initializer."""
	global _SLOTS
	try:
		if slots is not None:
			_SLOTS = (slots.get_lock(), slots.get_obj())
		if space_array is not None:
			_init_space_share(space_array)
		if rate_share is not None:
			_init_rate_share(*rate_share)
		_init_worker()
	except (KeyboardInterrupt, SystemExit):
		_end_by(_STOPPED or signal.SIGTERM)

def _initializer_36(executor, initargs):
	"""Python 3.6's ProcessPoolExecutor takes no initializer (3.7+), and a worker that does not fork from the parent (spawn,
	Windows's only start method; forkserver) inherits nothing of it: each of executor's workers runs _pool_worker_start with
	initargs first, as 3.7's would, handed as the process's own arguments, the one way a spawned process gets a shared value (a
	task's arguments cannot carry one). So -F's shared count reaches a -pfl job there (9.96 ignored the pace). Python 3.6's own
	_adjust_process_count, but for the worker's target."""
	def adjust():
		for _ in range(len(executor._processes), executor._max_workers):
			process = multiprocessing.Process(target=_process_worker_36,
				args=(executor._call_queue, executor._result_queue, initargs))
			process.start()
			executor._processes[process.pid] = process
	executor._adjust_process_count = adjust

def _process_worker_36(call_queue, result_queue, initargs):
	"""A Python 3.6 pool worker's start where the pool has no initializer (_initializer_36)."""
	_pool_worker_start(*initargs)
	concurrent.futures.process._process_worker(call_queue, result_queue)

def _fork_without_tempdir():
	"""Where multiprocessing starts workers by a fork server (Python 3.14's default on Linux) and no temporary directory takes a
	file, start them by fork, as Python 3.6 to 3.13 do there: the fork server makes its socket in the temporary directory as a
	pool starts its first worker, and a pooled run without one (/tmp read-only or full: a full disk is the case -rm is for)
	ended with exit 70 and a traceback, nothing done. main() asks it once, before any pool (a program that calls hpcp() keeps
	its own start method)."""
	if multiprocessing.get_start_method() == 'forkserver':
		# gettempdir keeps the directory it found in tempfile.tempdir, which _temp_candidates takes for one a program set (and
		# tries alone): put back as it was, so the held-file probe still goes on to the next directory where the first is full.
		before = tempfile.tempdir
		try:
			tempfile.gettempdir()
		except FileNotFoundError:
			multiprocessing.set_start_method('fork', force=True)
		finally:
			tempfile.tempdir = before

def _helpers_leave_cwd_out():
	"""multiprocessing starts its fork server and resource tracker (Python 3.14's default on Linux) and each spawned worker (macOS's)
	as `python -c`, which looks modules up in the working directory first: another's file there, or a project's own json.py. -P
	(Python 3.11+; before it -I) leaves that directory out; a worker takes this process's sys.path all the same, which
	multiprocessing hands it. main() asks it once, before any pool (a program that calls hpcp() keeps its own way). The function
	it wraps is multiprocessing's own (there in 3.6 to 3.15): on a Python without it hpcp runs, and the tests of this fail."""
	flags = getattr(multiprocessing.util, '_args_from_interpreter_flags', None)
	flag = '-P' if sys.version_info >= (3, 11) else '-I'
	if flags is not None:
		multiprocessing.util._args_from_interpreter_flags = lambda: [flag] + [given for given in flags() if given != flag]

def _register_worker_start():
	"""multiprocessing runs its after-fork hooks in each child it starts, before the child's work (a pool worker's loop):
	the worker sets itself up there (_init_worker), not at its first task, so one that never runs a task, or that its pool
	never counted (a stop landing as it was forked), still has its watch and ends when its parent does. main() registers it
	(not an import: a program that imports hpcp must not get hpcp's stops and parent watch in its own multiprocessing
	children). Under fork the registry is inherited, so every pool worker of the run sets up at its start (Python 3.6 has
	no other way); forkserver and spawn workers, which start from a new interpreter, set up in the pool's initializer
	(_pool_worker_start, Python 3.7+). The registry holds its key weakly: a module-level function lives as long as the module."""
	multiprocessing.util.register_after_fork(_init_worker, lambda init: init())

# The run settings hpcp() keeps in module globals. A pool worker that did not fork from the parent
# (spawn, forkserver) would otherwise run with the import-time defaults.
# The destinations the operator named (-d), absolute: what is followed and written through, as cp follows its destination
# argument; below them nothing is (_landing_of, _dest_directory). RUN_ID: one hpcp() run, so the descriptors a process's door
# holds (_dest_directory) never outlive it.
NAMED_DESTS = frozenset()
RUN_ID = None
# The named destinations that are directories when the run's copy starts, as named (a link followed): {path (absolute):
# (st_dev, st_ino)}, the run's pin. Each process checks a named destination against it as its door opens it
# (_dest_directory): a worker that opens it later (a fresh one: forkserver, Python 3.14's default on Linux; spawn, macOS's)
# never follows a swap of it for a link to another directory. One the run makes later is pinned by each process's open. The
# parent keeps each pin's descriptor open for the run (_named_ids), so a mount below a destination cannot expire meanwhile.
NAMED_IDS = {}
_TASK_SETTINGS = ('NAMED_DESTS', 'RUN_ID', 'NAMED_IDS', 'CONTENT_ONLY', 'WRITE_BESIDE', 'READ_FIRST', 'NO_CREATE_DIR', 'NO_DIRECTORY_SYNC', 'SYNC_COPIES', 'RANDOM_DESTINATION_SELECTION', 'HASH_SIZE', 'COMMAND_TIMEOUT',
	'BYTES_RATE_LIMIT', 'FILES_RATE_LIMIT', 'MIRROR_FS_PARAMS', 'REMOVE_FILES_WHILE_LISTING')

def _submit_task(executor, func, *args, **kwargs):
	"""Submit func to a process pool (a _pool) with this process's run settings; collect it with _task_result."""
	settings = {name: globals()[name] for name in _TASK_SETTINGS}
	# What _copy_pool asked once for the run's workers (_held_route): the same cp and the same /proc in every process of it.
	settings['_HELD_GIVEN'] = (_HELD[1],) if _HELD[0] == os.getpid() else None
	return executor.submit(_run_task, settings, func, *args, **kwargs)

def _run_task(settings, func, *args, **kwargs):
	"""Worker side of _submit_task: (result, the errors func recorded, None, its lines), or (None, errors, crash text, lines)
	when it raised.

	ERRORS is process-local, so the errors go back through the future; a reused worker never carries them into its next task.
	The lines it printed (_line: eprint's, whole, and those it writes itself) go back too, for the parent to print (_settled).
	"""
	global _IN_TASK, _TASK_LINES_OVER, _RESULT_OUT
	# A new job: the last one's result has gone.
	_RESULT_OUT = False
	try:
		if _STOPPED_PID == os.getpid():
			# A stop the pool's worker loop took for an earlier task's error, or (Python 3.7+) its result's, or one recorded while
			# its result went back (_RESULT_OUT): kept, the worker would run this task whole, every later stop ignored as handled.
			_end_by(_STOPPED)
		_init_worker()
		globals().update(settings)
		error_start = len(ERRORS)
		del _TASK_LINES[:]
		_TASK_LINES_OVER = 0
		# In a task from here (the parent never kills a worker in one, _pool) until its cleanup has run.
		_slot_state(True)
		_IN_TASK = True
		try:
			outcome = func(*args, **kwargs), ERRORS[error_start:], None, _task_lines()
			# From here a stop is only recorded (_stop): the result goes back whole, with this job's lines, and the worker ends
			# at its next job's start or at the next stop. Not when a stop came during the task (Python dropped its
			# KeyboardInterrupt, and the task went on): the worker ends below, as it would have in the task.
			_RESULT_OUT = _STOPPED_PID != os.getpid()
		except Exception as e:
			outcome = None, ERRORS[error_start:], f'{type(e).__name__}: {e}', _task_lines()
			_RESULT_OUT = _STOPPED_PID != os.getpid()
		finally:
			if _STOPPED_PID == os.getpid() and not _RESULT_OUT:
				# A stop came during the task, and the worker ends below with no result to carry this job's lines to the parent:
				# written here (a temporary file it could not remove, a sparse retry's 'Error copying', the FAT attributes line),
				# as 9.96 wrote them, as they happened. Still in the task (_IN_TASK), so the second stop a Ctrl-C brings (the
				# terminal's, then the parent's pass-on, _pass_stop_on) is ignored by _stop and does not end the worker partway.
				_write_task_lines()
			_IN_TASK = False
			del ERRORS[error_start:]
			del _TASK_LINES[:]
			_TASK_LINES_OVER = 0
			if _STOPPED_PID == os.getpid() and not _RESULT_OUT:
				# A stop came during the task: its cleanup has run, or the KeyboardInterrupt never got here (Python reports and
				# drops one raised in a weakref callback or a __del__, and the task went on). Either way the worker ends.
				_end_by(_STOPPED)
			# Between tasks: nothing of this one is left (no temporary or torn file, no fsync in flight).
			_slot_state(False)
		return outcome
	except (KeyboardInterrupt, SystemExit):
		if _STOPPED_PID != os.getpid():
			raise
		# A stop (_stop) at the task's start or end: the worker ends as the signal asked. Let through, the pool's worker loop
		# would take it for the task's error and keep the worker (except BaseException, Python 3.6 to 3.14).
		_end_by(_STOPPED)

def _write_task_lines():
	"""A stopped pool worker's lines (_task_lines), written where they would have been: stderr ones, the first from the line start
	(as the space warning's), and stdout ones as they are, stdout flushed first on its own (with stdout closed, >&-, 10.00 wrote
	none of the stderr ones). Never raises: the worker is on its way out."""
	start = _line_start()
	for stream, text in _task_lines():
		_flush(sys.stdout)
		with contextlib.suppress(Exception):
			if stream == 'err':
				sys.stderr.write(start + text)
				sys.stderr.flush()
				start = ''
			else:
				sys.stdout.write(text)
				sys.stdout.flush()

def _print_lines(lines):
	"""A task's lines (_task_lines), each where _line puts it: stderr's, stdout's, a note once a run."""
	for stream, text in lines:
		_line(text, None if stream == 'err' else sys.stdout, note=stream == 'note')

def _settled(future, report=True):
	"""(result, errors, crash) of a done _submit_task future, the task's lines printed here, each where _line puts it (report
	False leaves them out, kept for the pool's exit, _HELD_LINES: for a caller whose next step meets and reports again what the
	task could not do, a step a stop skips). What it failed with is the worker's, a stop
	(SystemExit, KeyboardInterrupt: the pool's worker loop sends back one raised as it sent a result) included, and becomes a
	crash; a stop of this process's own is raised on. A BrokenProcessPool marks the pool (_POOL_BROKEN). The lines are printed
	after the result is read, outside what makes a crash: a print that failed was taken for the task's (9.97)."""
	global _POOL_BROKEN
	try:
		result, errors, crash, lines = future.result()
	except Exception as e:
		error = e
	except BaseException as e:
		try:
			theirs = future.exception(timeout=0)
		except Exception:
			theirs = None
		if e is not theirs:
			raise
		error = e
	else:
		if report:
			_print_lines(lines)
		elif _HELD_LINES is not None:
			_HELD_LINES.extend(lines)
		return result, errors, crash
	if isinstance(error, BrokenProcessPool):
		_POOL_BROKEN = True
	return None, [], f'{type(error).__name__}: {error}'

def _task_result(future, default, crash_prefix, report=True):
	"""A _submit_task future's result in the parent. The task's error lines are printed and the errors it recorded join ERRORS
	(without report, neither: the caller's next step meets and reports again what the task could not do); a task that raised,
	or whose worker died (BrokenProcessPool), is recorded under crash_prefix and gives default. Either way the other tasks go
	on (a broken pool then fails the next submit)."""
	result, errors, crash = _settled(future, report)
	if report:
		ERRORS.extend(errors)
	if crash is not None:
		eprint(f'{crash_prefix}: {crash}')
		return default
	return result

def _raise_task_failures(future):
	"""A _submit_task future's result, raising its recorded failures (and a crash) as one RuntimeError, as
	_call_raising_recorded_failures does in-process."""
	result, errors, crash = _settled(future)
	failures = [error for error in errors if _is_failure(error)]
	if crash is not None:
		failures.append(crash)
	if failures:
		raise RuntimeError('\n'.join(failures))
	return result

def _call_raising_recorded_failures(func, *args, **kwargs):
	"""Run func; the failures it records in ERRORS are taken out of ERRORS and raised as one RuntimeError."""
	error_start = len(ERRORS)
	try:
		result = func(*args, **kwargs)
		failures = [error for error in ERRORS[error_start:] if _is_failure(error)]
		if failures:
			raise RuntimeError('\n'.join(failures))
		return result
	finally:
		# A reused worker must not carry this task's errors into its next job;
		# an in-process caller reports the raised failures itself.
		del ERRORS[error_start:]

def _new_slots(count):
	"""Slots for a pool of count workers: (the parent's (lock, slots), what the initializer hands a worker), or (None, None)
	where none can be made (its workers then count as always in a task). Forked workers inherit an anonymous shared mapping
	and a lock, which leave no file (nothing to hand: a pool given another start method than the default gets no slots);
	forkserver and spawn ones get an Array through the initializer (as _space_share), from Python 3.7 (3.6's Array takes no
	'q')."""
	with contextlib.suppress(OSError, ImportError, ValueError, TypeError):
		if multiprocessing.get_start_method() == 'fork':
			import mmap
			return (multiprocessing.Lock(), memoryview(mmap.mmap(-1, 16 * count)).cast('q')), None
		if sys.version_info >= (3, 7):
			array = multiprocessing.Array('q', 2 * count)
			return (array.get_lock(), array.get_obj()), array
	return None, None

# The live counts a worker keeps (_new_live): a listing job's files, links and folders (a removal job uses the first).
_LIVE_CELLS = 3

def _new_live(count):
	"""Live counts for a pool of count workers (a pool's rate share, _pool): _LIVE_CELLS doubles a worker, one row for each of
	its slots (the worker in slot _MY_SLOT has the row _MY_SLOT // 2: _my_live), for a job to write what it has done so far
	into and the parent's progress line to read (_remove_trees_parallel, get_file_list_parallel). None where none can be made:
	the line then shows what the jobs return. Made as _new_slots makes its mapping, and for the same reason: Python 3.6 backs
	a multiprocessing.Array with a file in the temporary directory, which a full disk (the case -rm is for) cannot take, so
	forked workers inherit an anonymous shared mapping, which leaves no file; the other start methods get an Array through the
	initializer, from Python 3.7: on 3.6 their workers get no slot (_new_slots) to find their row by, so none is made there
	(9.96 made one for nothing)."""
	with contextlib.suppress(OSError, ImportError, ValueError, TypeError):
		if multiprocessing.get_start_method() == 'fork':
			import mmap
			return memoryview(mmap.mmap(-1, 8 * _LIVE_CELLS * count)).cast('d')
		if sys.version_info >= (3, 7):
			return multiprocessing.Array('d', _LIVE_CELLS * count, lock=False)
	return None

def _my_live():
	"""(the live counts, the index of this worker's first cell) in a pool worker that has them (_new_live), else (None, 0)."""
	live = _RATE_SHARE[3] if _RATE_SHARE is not None and _MY_SLOT is not None else None
	first = _MY_SLOT // 2 * _LIVE_CELLS if live is not None else 0
	if live is None or first + _LIVE_CELLS > len(live):
		return None, 0
	return live, first

def _live_sum(live, cell=0):
	"""What the workers have counted so far in their cell-th count (a pool's _new_live)."""
	return int(sum(live[index] for index in range(cell, len(live), _LIVE_CELLS)))

def _submit_36(executor, mask, fn, args, kwargs):
	"""ProcessPoolExecutor.submit of Python 3.6 (3.6.15), whose wakeup of the manager thread (_result_queue.put(None)) waits
	for good on the result queue's write lock when a worker ended holding it (stopped inside SemLock.__enter__): here the
	lock is taken in 0.1 s steps (_Done's and _wait's step, ten within the 1 s in which a stop is acted on), and in the process
	that runs main() (mask: the stops are blocked in this thread) each step looks for a stop _stop handles, recorded (_stop
	ran for one another thread took) or pending (every thread blocks it), and raises it before anything is registered. A
	signal ignored (nohup's SIGHUP) stays pending while blocked, and is no stop. A pool that broke meanwhile raises
	BrokenProcessPool, as submit does. The rest is 3.6's own: the work item registered, then the wakeup sent under the lock."""
	global _STOP_ACTED
	results = executor._result_queue
	if results._wlock is None:
		# Windows: 3.6's result queue has no write lock there (a pipe message is written whole), so its submit cannot hang on one
		return executor.submit(fn, *args, **kwargs)
	from concurrent.futures import _base
	from concurrent.futures.process import _WorkItem
	with executor._shutdown_lock:
		if executor._broken:
			raise BrokenProcessPool('A child process terminated abruptly, the process pool is not usable anymore')
		if executor._shutdown_thread:
			raise RuntimeError('cannot schedule new futures after shutdown')
		while not results._wlock.acquire(True, 0.1):
			if mask is not None and (_STOPPED_PID == os.getpid()
					or any(signal.getsignal(s) is _stop for s in signal.sigpending() if s in _STOPS)):
				_STOP_ACTED = True
				raise KeyboardInterrupt
			if executor._broken:
				raise BrokenProcessPool('A child process terminated abruptly, the process pool is not usable anymore')
		try:
			future = _base.Future()
			executor._pending_work_items[executor._queue_count] = _WorkItem(future, fn, args, kwargs)
			executor._work_ids.put(executor._queue_count)
			executor._queue_count += 1
			results._writer.send_bytes(multiprocessing.reduction.ForkingPickler.dumps(None))
		finally:
			results._wlock.release()
		executor._start_queue_management_thread()
		return future

class _pool:
	"""The one door to a process pool: `with _pool(max_workers) as executor:`, submitting with _submit_task(executor, ...) and
	waiting with _wait(futures, executor). Inside, the parent only loops (submits, waits, results, the progress bar): no cp,
	no prompt. A stop is acted on there within 1 s (_DEFER, _check_stop in _wait). Each worker can start (ProcessPoolExecutor
	never starts more than max_workers, and Python 3.6 to 3.14 replace none that died) gets a (pid, in a task) slot.

	Its exit: as concurrent.futures' own when the loop ended normally. After a stop or a broken pool, the stop (SIGTERM for a
	broken pool) is passed on, and the parent waits for the pool's workers, each second: from _WATCH_GRACE after the wait
	began, one between tasks is SIGKILLed (it is stuck on the pool's queue, or on a result half sent, and holds nothing of a
	file), and one in a task, or without a slot, is waited for with no bound, its cleanup never cut, with one line naming
	Ctrl-\\. After any other exception the futures not started are cancelled and the running ones end as they would, then
	the same wait. Either way the pool is then left without a join (_ABANDONED): its manager thread may be stuck for good; and
	the lines of what the loop held (_HELD_LINES, where the loop ended by a stop or a failure: one that ended by itself, on a
	broken pool, leaves them to its next step, which reports them again) and of the jobs done that no loop took are printed
	(_print_unread), as the pool begins to end and again once its workers have.
	space: the workers share the run's space-warning slots (_SPACE_WARNED); rate: the -pfl rate share under -F."""
	def __init__(self, max_workers, space=False, rate=None):
		self.max_workers = max_workers
		self.space = space
		self.rate = rate
		self.broken = False

	def __enter__(self):
		global _DEFER, _POOL_BROKEN, _SLOTS, _RATE_SHARE, _HELD_LINES
		self.outer = (_SLOTS, _RATE_SHARE, _HELD_LINES)
		_HELD_LINES = []
		_DEFER += 1
		try:
			# Processes of this run alive before this pool: an outer pool's, never this one's to wait for or kill.
			self.before = {child.pid for child in multiprocessing.active_children()}
			self.seen = set()
			self.gone_at = None
			# The futures not done yet: each leaves by its done callback (run by the pool's manager thread, or by a cancel). No
			# weak references: their callbacks run in the main thread, where a stop's KeyboardInterrupt is dropped.
			self.pending = set()
			# The futures no loop has been handed yet (_wait hands a loop the ones it found done): at a stop, the done ones among
			# them are jobs whose lines nobody prints but the pool's exit (_print_unread).
			self.unread = set()
			_POOL_BROKEN = False
			if sys.version_info < (3, 7):
				_quiet_36_pool_shutdown()
			# The slots' lock and the executor's queues are SemLocks: made with the stops blocked in the process that runs main(),
			# so a semaphore tracker Python 3.6 and 3.7 start for them (forkserver, spawn) starts with them blocked (hpcp()).
			mask = _block_stops() if os.getpid() == _MAIN_PID else None
			try:
				self.slots, handed = _new_slots(self.max_workers)
				# Forked workers (the fork start method; Python 3.6 hands them nothing) inherit these.
				_SLOTS = self.slots
				if self.rate is not None:
					_RATE_SHARE = self.rate
				space = _SPACE_WARNED[2] if self.space and _SPACE_WARNED is not None else None
				initargs = (handed, space, self.rate)
				kwargs = {'initializer': _pool_worker_start, 'initargs': initargs} if sys.version_info >= (3, 7) else {}
				self.executor = ProcessPoolExecutor(max_workers=self.max_workers, **kwargs)
				if not kwargs and multiprocessing.get_start_method() != 'fork':
					_initializer_36(self.executor, initargs)
				if (3, 9) <= sys.version_info < (3, 12):
					self.executor._processes = _Workers()  # before the first submit, which hands it to the manager thread
			finally:
				_restore_stops(mask)
		except BaseException:
			_DEFER -= 1
			_SLOTS, _RATE_SHARE, _HELD_LINES = self.outer
			raise
		return self

	def submit(self, func, *args, **kwargs):
		"""executor.submit, with the stops blocked in the process that runs main() (a library caller's are left alone): a
		worker it starts (and a fork server, which every later worker forks from) starts with them blocked, and lets them in
		once set up (_init_worker). A stop meanwhile is recorded at the restore (_stop, inside the region). On Python 3.6 hpcp's
		own copy of its submit (_submit_36), which acts on a stop while a dead worker holds the result queue's lock."""
		# A stop recorded inside the region starts no more work: the loop acts on it here, as at its wait.
		_check_stop()
		mask = _block_stops() if os.getpid() == _MAIN_PID else None
		try:
			if sys.version_info >= (3, 7):
				future = self.executor.submit(func, *args, **kwargs)
			else:
				future = _submit_36(self.executor, mask, func, args, kwargs)
		finally:
			_restore_stops(mask)
		self.pending.add(future)
		self.unread.add(future)
		future.add_done_callback(self.pending.discard)
		return future

	def _print_unread(self):
		"""The lines the loop held (_HELD_LINES), then those of each job that is done and that no loop has taken: a job that
		returned a moment before a stop is read by nobody once the loop raises it, and its lines (a sparse retry's 'Error
		copying', a warning, an error line, its crash) come back only with its result. Whatever its loop reports (a stop skips the
		step that meets again what a job could not do); a job that failed or was cancelled has none to give. Printed, not
		recorded: the run's error list is its loop's."""
		held = _HELD_LINES or []
		with contextlib.suppress(Exception):
			_print_lines(held)
		del held[:]
		for future in [future for future in self.unread if future.done()]:
			self.unread.discard(future)
			with contextlib.suppress(Exception):
				if not future.cancelled() and future.exception(timeout=0) is None:
					_, _, crash, lines = future.result()
					_print_lines(lines)
					if crash is not None:
						_line(f'A pool job crashed: {crash}\n')

	def _states(self):
		"""{pid: in a task} for the workers that took a slot."""
		states = {}
		if self.slots is not None:
			slots = self.slots[1]
			for index in range(0, len(slots), 2):
				pid = slots[index]
				if pid:
					states[pid] = bool(slots[index + 1])
		return states

	def _alive(self):
		return [child for child in multiprocessing.active_children() if child.pid not in self.before]

	def watch(self, done):
		"""One pass of a pool loop's wait (_wait): a worker that died while nothing completes for _WATCH_GRACE means the pool's
		manager thread is stuck (a pool that sees a death fails every future at once), on a result the dead worker half wrote
		(the parent holds the result pipe's write end too, so the read never ends): the run ends with 191, as a broken pool's.
		Workers never end on their own while a pool runs (no max_tasks_per_child), except on a stop, acted on before this."""
		if done:
			self.gone_at = None
			return
		alive = {child.pid for child in self._alive()}
		self.seen |= alive | set(self._states())
		if not self.seen - alive:
			self.gone_at = None
		elif self.gone_at is None:
			self.gone_at = time.monotonic()
		elif time.monotonic() - self.gone_at >= _WATCH_GRACE:
			self.broken = True
			raise RuntimeError('Copy process crashed: a pool worker died and its pool stopped answering')

	def __exit__(self, kind, error, tb):
		global _DEFER, _ABANDONED, _SLOTS, _RATE_SHARE, _HELD_LINES
		try:
			stopped = kind is not None and issubclass(kind, (KeyboardInterrupt, SystemExit))
			broken = self.broken or _POOL_BROKEN or (kind is not None and issubclass(kind, BrokenProcessPool))
			if kind is None and not broken:
				self.executor.shutdown(wait=True)
				# Let go of it here, inside the region: its parts' weakref callbacks and finalizers run as it goes, where a stop
				# is only recorded (_stop); outside, Python would drop one raised in them.
				self.executor = self.slots = None
				return False
			if not (stopped or broken):
				# A failure in the loop, with no stop: what is not started is cancelled, and what runs (with the calls already
				# queued, which no cancel reaches) ends as it would. A stop meanwhile, or the pool stuck on a dead worker, ends
				# this wait (_wait). The jobs it finds done stay unread: no loop takes them now, and their lines are printed below.
				for future in list(self.pending):
					future.cancel()
				with contextlib.suppress(KeyboardInterrupt, RuntimeError):
					while self.pending:
						self.unread.update(_wait(set(self.pending), self))
			# Every way out but the normal one: the lines of what the loop held and of the jobs done that no loop took, before
			# the workers are told to end (one finishing a big file can take long). Then a stop ends each worker: idle ones at
			# once, busy ones (after a stop or a broken pool) by their cleanup. SIGTERM for a broken pool or a failure.
			if kind is None:
				# The loop ended by itself (its pool broke after its last submit): its next step runs, and reports again what its
				# jobs could not do (printed here, each line would show twice). A job done that no loop took is none: a loop that
				# ended by itself took them all.
				del _HELD_LINES[:]
			self._print_unread()
			_pass_stop_on(_STOPPED or signal.SIGTERM)
			self._wait_for_workers()
			if not self.broken:
				# A job that returned as its worker ended: its result may still be on its way through the pool's thread, which
				# reads results before it marks the pool broken for the workers gone. As long as a pool may stay silent after a
				# worker died (_WATCH_GRACE); not where the pool was found stuck (watch).
				with contextlib.suppress(Exception):
					concurrent.futures.wait([future for future in self.unread if not future.done()], timeout=_WATCH_GRACE)
			self._print_unread()
			# From 3.9 the manager thread is told to end, before main()'s finalizers close the queues it may still close itself.
			# Not before: 3.6's shutdown puts a wakeup into the result queue under a lock a killed worker may hold, and 3.7's and
			# 3.8's close the manager thread's pipes and call queue under it (a traceback from that thread).
			if sys.version_info >= (3, 9):
				self.executor.shutdown(wait=False, cancel_futures=True)
			_ABANDONED = True
			_LEFT.append(self.executor)
			return False
		finally:
			_DEFER -= 1
			_SLOTS, _RATE_SHARE, _HELD_LINES = self.outer

	def _wait_for_workers(self):
		"""Wait for this pool's processes to end, as the class says."""
		started, said = time.monotonic(), False
		while True:
			alive = self._alive()
			if not alive:
				return
			if time.monotonic() - started >= _WATCH_GRACE:
				states = self._states()
				idle = [child for child in alive if states.get(child.pid) is False]
				for child in idle:
					with contextlib.suppress(OSError):
						os.kill(child.pid, getattr(signal, 'SIGKILL', signal.SIGTERM))
				# One deadline for them all: a SIGKILLed process not in an uninterruptible wait exits in milliseconds, 1 s covers a
				# loaded host, and -j 64 must not wait 64 s.
				deadline = time.monotonic() + 1
				for child in idle:
					child.join(max(0, deadline - time.monotonic()))
				alive = [child for child in alive if states.get(child.pid) is not False]
				if alive and not said:
					said = True
					_say(f'Waiting for {len(alive)} worker(s) still finishing a file (pids {", ".join(str(child.pid) for child in alive)}): '
						'Ctrl-\\ ends hpcp now, which may leave a temporary file or a torn file there')
			if alive:
				multiprocessing.connection.wait([child.sentinel for child in alive], timeout=1)

class _Workers(dict):
	"""A pool's {pid: worker process} (ProcessPoolExecutor._processes) on Python 3.9 to 3.11, whose values() is a copy. From
	3.9 a forkserver or spawn pool starts its workers as work comes, in submit, under the lock that the manager thread does not
	take on a worker's death before 3.12 (terminate_broken): its walk over the workers met one being added, and its thread's
	`RuntimeError: dictionary changed size during iteration` traceback was printed after an early Ctrl-C (EL7, Python 3.11,
	spawn: 8 of 12 batches of the early-stop test). A copy is taken in C, which no other thread can cut."""
	def values(self):
		return list(dict.values(self))

_QUIETED_36 = []

def _quiet_36_pool_shutdown():
	"""Python 3.6's pool manager thread raises queue.Full out of its shutdown_worker when a worker dies while the call queue
	is full (a stop ends the workers), and threading prints its traceback; 3.7's shutdown_worker catches it. The pool is
	broken by then, its futures failed and its workers terminated: the thread just ends, quietly. Once per process."""
	if _QUIETED_36:
		return
	real = concurrent.futures.process._queue_management_worker
	def _queue_management_worker(*args, **kwargs):
		try:
			return real(*args, **kwargs)
		except queue.Full:
			return None
	concurrent.futures.process._queue_management_worker = _queue_management_worker
	_QUIETED_36.append(real)

def _wait(futures, pool, timeout=1):
	"""The one wait of every pool loop: the futures done within timeout seconds (1: most loops refresh the progress bar each
	second; -rm's and the listing's -pfl loops ask for the time their progress line is due), then the parent's stop acted on
	(_check_stop), then the pool watched (_pool.watch). So a stop is acted on within 1 s in every loop, and a pool stuck on
	a dead worker ends the run. The jobs it returns are the loop's to read from then on (_pool.unread): the stop is raised
	first, so that the pool's exit (_pool._print_unread) prints the lines of those it found done."""
	done, _ = concurrent.futures.wait(futures, timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED)
	_check_stop()
	pool.unread.difference_update(done)
	pool.watch(done)
	return done

#%% -- Exclude --
def is_excluded(path, exclude=None, directory=False):
	"""
	Check if a given path is excluded based on a list of patterns.

	Args:
		path (str): The path to check.
		exclude (list[str], optional): List of patterns to exclude. Defaults to None.
		directory (bool, optional): path is a directory: a pattern with a slash at its end ('keep/', rsync's form, and what
			a shell's Tab gives) names directories only, and matches one written without its slash too. Defaults to False.

	Returns:
		bool: True if the path is excluded, False otherwise.

	Examples:
		>>> is_excluded('/data/tmp/cache', ['*/cache'])
		True
		>>> is_excluded('/data/tmp/cache', ['*/logs'])
		False
		>>> is_excluded('/data/tmp/cache', None)
		False
		>>> is_excluded('/data/tmp/cache', ['*/cache/']), is_excluded('/data/tmp/cache', ['*/cache/'], directory=True)
		(False, True)
	"""
	if not exclude:
		return False
	fits, fits_directory, _, paths = _exclude_tests(frozenset(exclude))
	if fits(os.path.normcase(path)) or directory and fits_directory and fits_directory(os.path.normcase(path + '/')):
		return True
	if not paths or path.startswith(os.sep) or os.path.isabs(path):
		return False
	# A path in exclude names a place, however a listing spells its way there ('out/keep' for '-d out/'): it is held against the full path.
	return is_excluded(os.path.abspath(path) + (os.sep if path.endswith(os.sep) else ''), paths, directory)

@functools.lru_cache(maxsize=64)
def _exclude_tests(exclude):
	"""exclude (a frozenset of patterns) for is_excluded: the match of one expression that joins them all, so that twenty cost a listing
	little more than one; that of those with a slash at their end (None where there is none); those from '/'; and the paths among these."""
	def joined(patterns):
		return re.compile('|'.join(fnmatch.translate(os.path.normcase(pattern)) for pattern in patterns)).match
	directories = [pattern for pattern in exclude if pattern.endswith('/')]
	return joined(exclude), joined(directories) if directories else None, frozenset(_absolute_patterns(exclude)), frozenset(_paths(exclude))

def _path_and_parents(path, stop=None):
	"""path, then each directory above it, ending below stop (exclusive) or at the filesystem root."""
	while path != stop:
		yield path
		parent = os.path.dirname(path)
		if parent == path:
			return
		path = parent

def _excluded_or_below(path, exclude, stop=None, directory=False):
	"""True when path, or a directory above it below stop, matches exclude: the listing prunes an excluded directory
	with everything below it, so a path reached another way (a symlink's target) is checked against its parents too,
	but (with stop) not above where the listing could have reached it. directory: path is one itself."""
	if not exclude:
		return False
	path = os.path.normpath(os.path.abspath(path))
	return any(is_excluded(part, exclude, directory or part != path) for part in _path_and_parents(path, stop))

def _absolute_patterns(exclude):
	return [pattern for pattern in exclude or () if pattern.startswith('/')]

def _is_path(pattern):
	"""Whether pattern is a path, neither a name (cache/) nor one with a '*', '?' or set in it."""
	return '/' in pattern.rstrip('/') and _plain_part(pattern) == pattern

def _paths(exclude):
	"""The paths from '/' in exclude: each is a place, whatever links lead to it (_by_every_name), where a pattern with a '*' is held against
	names as they are written. Without those that a slash ends: one fits a root that is spelled so (/backup/ for -d /backup/), no more."""
	return [pattern for pattern in _absolute_patterns(exclude) if not pattern.endswith('/') and _is_path(pattern)]

def _in_excluded_place(directory, exclude):
	"""Whether a pattern from '/' in exclude names directory, or one that it lies in, as it is spelled; or a path does where links lead it
	(/home/u/old, a link to /data/archive/u, for /data/archive)."""
	patterns, paths = _exclude_tests(frozenset(exclude or ()))[2:]
	return (_excluded_or_below(directory, patterns, directory=True) or
		bool(paths) and _excluded_or_below(os.path.realpath(directory), paths, directory=True))

def _plain_part(pattern):
	"""What pattern begins with, up to its first '*', '?' or set, those that glob.escape wrote aside: that part stands for itself."""
	return re.match(r'(?:[^*?\[]|\[[*?\[]\])*', pattern).group()

def _unescaped(plain):
	"""The name that glob.escape made plain of."""
	return re.sub(r'\[([*?\[])\]', r'\1', plain)

def _as_the_kernel_finds(pattern):
	"""pattern, one from '/', with the directories it begins with (_plain_part) as the kernel finds them: links and '..' followed. Its
	last name stays as it is: a link there is itself what is named, as in a source. (A path goes without a slash at its end: with one it
	fits a root that is spelled so, and that only as the operator wrote it.)"""
	if _plain_part(pattern) == pattern:
		pattern = pattern.rstrip('/') or '/'
	way = _plain_part(pattern).rpartition('/')[0]
	return glob.escape(os.path.realpath(_unescaped(way) or '/').rstrip('/')) + pattern[len(way):]

def _by_name(patterns, real, name):
	"""What patterns, all from '/', say of single things in the directory real, as patterns that call that directory name. One that is about
	all of it ('/data/*' for /data, or for /data/x) says nothing here, nor does real itself: name can be a link, an entry like any other."""
	way = glob.escape(real.rstrip('/')) + '/'
	return {glob.escape(name) + '/' + pattern[len(way):] for pattern in patterns if pattern.startswith(way) and pattern[len(way):].strip('*')}

def _by_every_name(exclude, roots):
	"""exclude, with each path in it (_paths) also as the listings of roots, the sources and destinations of this run, spell the place it
	names. Every link that leads to a place gives it a name; a listing has the one that its root was named by, and an exclude may be
	written with another: the shell's $PWD, what realpath prints, what a quota report holds. So the directories on the way are read as
	the kernel reads them, and what each link on the way to a root leads to is called by the link too.
	A pattern with a '*' gets no other name: '/mnt/*' in a general list would stand for all of a source that a link leads into /mnt."""
	places = {_as_the_kernel_finds(path) for path in _paths(exclude)}
	names, seen = {}, set()
	# (A list can name every file of a tree: its directories say as much.)
	for root in {os.path.dirname(root) if isinstance(root, _ListedSource) else root for root in roots} if places else ():
		for part in _path_and_parents(os.path.abspath(root)):
			if part in seen:
				break
			seen.add(part)
			if os.path.islink(part):
				names[part] = os.path.realpath(part)
	return frozenset(exclude or ()).union(places, *(_by_name(places, real, name) for name, real in names.items()))

def _in_words_of(root, exclude):
	"""exclude for a listing of root: where that is written relative ('out/', '.'), each pattern that goes on below it, from '/' or at any
	depth ('*/out/keep'), also as the listing spells what is in it; a path as that alone, where is_excluded would work out the full path
	of every entry."""
	if not exclude or os.path.isabs(root):
		return exclude
	_, _, patterns, paths = _exclude_tests(frozenset(exclude))
	contents = _listed_root(root).endswith('/')  # (a path can name a file or a link that is root itself)
	place, name = os.path.abspath(root), root[:-1] if root.endswith('/') else root
	at_any_depth = [pattern[2:] for pattern in exclude if pattern.startswith('*/')]
	words = _by_name(patterns, place, name).union(*(_by_name(at_any_depth, place[slash.end():], name) for slash in re.finditer('/', place)))
	return frozenset(exclude).difference(paths if contents else ()).union(words) if words or contents else exclude

def format_exclude(exclude = None,exclude_file = None) -> frozenset:
	"""
	Format and normalize exclusion patterns for path matching.

	This function processes exclusion patterns from both a list and an optional file.
	It normalizes paths by replacing consecutive slashes with a single slash and
	ensures patterns have appropriate prefixes for glob-style matching.

	Parameters:
		exclude (iterable, optional): Collection of path patterns to exclude. 
			Defaults to None (empty set).
		exclude_file (str, optional): Path to a file containing exclusion patterns, 
			one per line. Defaults to None.

	Returns:
		frozenset: A frozen set of normalized exclusion patterns.

	Note:
		- Patterns not starting with '/' will have '*/' prepended unless they already start with '*/'.
		- One with a part '.' or '..' ('./run/keep', '../run/keep') is a path from the working directory, as such a source is; 'run/keep'
		  is that path too, beside a 'run/keep' at any depth.
		- One with a '[' in it ('job[3]') is the name written so as well.
		- A slash at the end of a name or of a pattern with a '*' ('keep/') is for directories only; a path is what stands there with or
		  without one.
		- The function handles errors gracefully if the exclude_file doesn't exist, can't be read or holds a NUL (hpcp() then removes nothing).

	Examples:
		>>> sorted(format_exclude(['cache', '*/logs']))
		['*/cache', '*/logs']
		>>> sorted(format_exclude(['/data//keep', '/data/run/../old/']))
		['/data/keep', '/data/old', '/data/old/']
		>>> format_exclude(None)
		frozenset()
	"""
	exclude = set(_path_words(exclude))
	if exclude_file:
		if os.path.exists(exclude_file):
			try:
				# surrogateescape: a name in another encoding is held as Python holds it in a path, and costs no other line.
				with open(exclude_file,'r',errors='surrogateescape') as f:
					text = f.read().lstrip('\ufeff')  # (the mark that Windows' editors put before the first line)
				exclude.update(line for line in text.split('\n') if '\0' not in line)
				if '\0' in text:
					# (Or what a crash left of a list.) What it names beside those lines is not known.
					eprint(f"Exclude file read error: {exclude_file} holds a NUL (from find -print0, or UTF-16 text?): write one pattern on each line")
			except Exception:
				eprint(f"Exclude file read error: Error encountered while reading exclude file {exclude_file}, skipping")
		else:
			eprint(f"Exclude file not exist: Exclude file {exclude_file} does not exist, skipping")

	try:
		here = os.getcwd()
	except OSError:
		here = ''  # (removed: no source is found from it either)
	def spelled(pattern):
		"""pattern as a listing spells the paths it is matched against: with no '//', '.' or '..'."""
		dots = {os.curdir, os.pardir}.intersection(pattern.split('/'))
		if pattern.startswith('/') or dots:
			pattern = pattern if pattern.startswith('/') else glob.escape(here) + '/' + pattern
			# A '..' after a link: a source that is written so is what the kernel finds there, a destination what the text says.
			ways = [pattern, _as_the_kernel_finds(pattern)] if os.pardir in dots else [pattern]
			words = [os.path.normpath(re.sub(r'/+', '/', way)) + ('/' if way.endswith('/') and way.strip('/') else '') for way in ways]
		else:
			words = [re.sub(r'/+', '/', pattern if pattern.startswith('*/') else '*/' + pattern)]
		# A path ('/data/old/', 'app/now/' at any depth) is what stands there, a link too, whether or not a slash ends it (a shell's Tab
		# writes one); after a name, or with a '*' in it, a slash is for directories.
		return words + [word.rstrip('/') for word in words if _is_path(word[2:] if word.startswith('*/') else word)]
	# A blank value (an empty -e, a blank line in an -x file) would become '*/', which matches every root: skip it.
	exclude = {pattern for pattern in exclude if pattern.strip()}
	# A name with a '[' in it is that name too, as every other word is ($PWD in a job's directory 'job[3]'; a list of names in an -x
	# file): as a pattern, '[3]' stands for '3'.
	exclude |= {pattern.replace('[', '[[]') for pattern in exclude}
	# 'run/keep' is that place from the working directory too: a relative root ('-d run/') is not spelled with a '/' before 'run'.
	exclude |= {'./' + pattern for pattern in exclude if here and '/' in pattern.rstrip('/') and not pattern.startswith(('/', '*/'))}
	return frozenset(itertools.chain.from_iterable(map(spelled, exclude)))

#%% -- DD --
def _dev_path(kernel_name):
	"""/dev path of a block device from its kernel (lsblk, sysfs) name: a '!' spells a '/' (cciss!c0d0p1 is
	/dev/cciss/c0d0p1). Never relative to the path the disk was given by (a /dev/disk/by-id link)."""
	return '/dev/' + kernel_name.replace('!', '/')

_LSBLK_PAIR_RE = re.compile(r'([A-Z][A-Z0-9:_-]*)="((?:[^"\\]|\\.)*)"')

def _lsblk_pairs(line):
	"""{column: value} of one `lsblk -P` line (KEY="value" pairs; lsblk writes special characters as \\xNN)."""
	return {key: _udev_decode(value) for key, value in _LSBLK_PAIR_RE.findall(line)}

def _lsblk_disk_rows(disk, columns):
	"""(disk row, partition rows) of `lsblk -p -nb -P -o <columns>,KNAME,PKNAME,TYPE disk`, each row the list of the
	asked columns' values.

	lsblk is asked for full paths (-p): it names each node itself (cciss, by-id and kpartx nodes alike), so no path
	is built here from the kernel names. The first row is the disk itself. lsblk also lists every device stacked on
	the disk's partitions (LVM, LUKS and dm-linear devices, md arrays) and those devices' own partitions (md127p1 of a
	partitioned md array built on the disk): a row is a partition of the disk only when its parent (PKNAME) is the
	disk itself (its KNAME) and it is a partition: the kernel says so in sysfs (_is_kernel_partition), or TYPE is part
	(a kpartx partition is a dm device, which the kernel knows nothing about; lsblk 2.23.2 and 2.32.1 call a loop
	device's partitions TYPE loop, so TYPE alone misses those). -P prints KEY="value" pairs, so the disk's empty
	PKNAME cannot shift the columns.
	"""
	names = columns.split(',')
	# A partition table just read or written by sgdisk (a read-write open) makes udev re-read it and remove and re-add
	# the partition nodes a few ms later: unsettled, lsblk can list a partition as missing, or without its type.
	_udev_settle()
	lines = run_command_in_multicmd_with_path_check(['lsblk', '-p', '-nb', '-P', '-o', columns + ',KNAME,PKNAME,TYPE', disk], strict=True, extra_env=_C_LOCALE)
	rows = [_lsblk_pairs(line) for line in lines if line.strip()]
	if not rows:
		raise RuntimeError(f'Disk error: lsblk printed nothing for {disk}')
	disk_row = rows[0]
	partitions = [row for row in rows[1:] if row.get('PKNAME') == disk_row.get('KNAME')
		and (row.get('TYPE') == 'part' or _is_kernel_partition(row.get('KNAME', '')))]
	return [disk_row.get(name, '') for name in names], [[row.get(name, '') for name in names] for row in partitions]

def get_largest_partition(disk):
	"""
	Get the largest partition on the disk (see _lsblk_disk_rows: devices stacked on its partitions, and their own partitions, are not partitions).

	Args:
		disk (str): The disk name or path.

	Returns:
		str: The path of the largest partition on the disk, or the disk itself when it has no partitions.
	"""
	disk_row, partitions = _lsblk_disk_rows(disk, 'NAME,SIZE')
	if not partitions:
		return disk_row[0]
	# sort by size
	return sorted(partitions, key=lambda row: int(row[1]))[-1][0]

def get_partitions(disk):
	"""Get all the partitions on the disk, as lsblk names their nodes (see _lsblk_disk_rows: devices stacked on its
	partitions, and their own partitions, are not partitions).

	Args:
		disk (str): The disk name or path.

	Returns:
		list: A list of partition paths.

	"""
	_, partitions = _lsblk_disk_rows(disk, 'NAME,SIZE')
	return [row[0] for row in partitions]

def get_fs_type(path):
	"""
	Get the filesystem type of the path.

	Args:
		path (str): The path for which to determine the filesystem type.

	Returns:
		str: The filesystem type of the path.
	"""
	fs_type = run_command_in_multicmd_with_path_check(["lsblk", '-nbl', '-o', 'FSTYPE', path],strict=True,extra_env=_C_LOCALE)[0].strip()
	return fs_type

_FS_FIX_COMMANDS = {
	'ext4':     ['e2fsck', '-f', '-y'],
	'ext3':     ['e2fsck', '-f', '-y'],
	'ext2':     ['e2fsck', '-f', '-y'],
	'btrfs':    ['btrfs', 'check', '--repair'],
	'xfs':      ['xfs_repair', '-L'],
	'f2fs':     ['fsck.f2fs', '-a', '-f'],
	'ntfs':     ['ntfsfix'],
	'fat32':    ['fsck.fat', '-w', '-r', '-l', '-a', '-v'],
	'fat16':    ['fsck.fat', '-w', '-r', '-l', '-a', '-v'],
	'fat12':    ['fsck.fat', '-w', '-r', '-l', '-a', '-v'],
	'fat':      ['fsck.fat', '-w', '-r', '-l', '-a', '-v'],
	'vfat':     ['fsck.fat', '-w', '-r', '-l', '-a', '-v'],
	'exfat':    ['fsck.exfat', '-p', '-y'],
	'hfsplus':  ['fsck.hfsplus', '-y'],
	'hfs':      ['fsck.hfs', '-y'],
	'jfs':      ['fsck.jfs', '-y'],
	'reiserfs': ['fsck.reiserfs', '-y'],
	'ufs':      ['fsck.ufs', '-y'],
	'minix':    ['fsck.minix', '-a'],
}
_FS_FIX_UNSUPPORTED = {'udf', 'bfs'}

#%% -- Filesystem Parameter Mirroring --
# Probe a source filesystem for the parameters mkfs would otherwise pick by
# default (geometry + features), so a dd-mode clone is not silently rebuilt
# with the building host's defaults. Registries are filled in below.
_FS_PARAM_PROBES = {}
_FS_MKFS_BUILDERS = {}

def probe_fs_params(target_partition, fs_type):
	"""
	Read the creation parameters of an existing filesystem.

	Args:
		target_partition (str): Path to the partition holding the filesystem.
		fs_type (str): Filesystem type as reported by blkid (e.g. 'ext4').

	Returns:
		dict: Opaque, filesystem-specific parameters for the matching builder in
			_FS_MKFS_BUILDERS. Empty dict when the type is unknown, the probe tool
			is missing, or parsing fails. This function never raises: a failed
			probe must degrade to default mkfs behaviour, not abort a copy.
	"""
	probe = _FS_PARAM_PROBES.get(fs_type)
	if not probe:
		return {}
	# A probe tool can fail (e.g. a dirty FAT bit makes fsck.fat exit non-zero) and
	# still be a correct, quiet degrade to {} - but run_command_in_multicmd_with_path_check
	# appends "Task return code error: ..." to the global ERRORS even with quiet=True,
	# and that prefix IS in ERROR_TO_RETURNCODE_TABLE, so it would otherwise poison
	# hpcp's exit code after a fully successful copy. Snapshot and truncate ERRORS
	# back to this mark on the way out so nothing appended during this probe call
	# survives it. Probing is strictly serial (get_partition_infos iterates
	# partitions one at a time), so this can only ever discard messages this same
	# probe call appended - never another operation's errors.
	mark = len(ERRORS)
	try:
		return probe(target_partition) or {}
	except Exception as e:
		# Use a plain print here, not eprint: eprint's own ERRORS.append() would
		# just be wiped by the finally below anyway, and this keeps the intent
		# (stderr diagnostic, not a copy-breaking error) obvious at the call site.
		print(f"FS param probe warning: Could not read {fs_type} parameters from {target_partition}: {e}", file=sys.stderr)
		return {}
	finally:
		del ERRORS[mark:]

def build_mkfs_params(fs_type, fs_params):
	"""
	Translate probed filesystem parameters into mkfs arguments.

	Args:
		fs_type (str): Filesystem type as reported by blkid.
		fs_params (dict): The dict returned by probe_fs_params for the same type.

	Returns:
		list: Extra argv fragments to splice into the mkfs command, or an empty
			list when the type is unknown, params are empty, or building fails.
			This function never raises.
	"""
	if not fs_params:
		return []
	builder = _FS_MKFS_BUILDERS.get(fs_type)
	if not builder:
		return []
	# Same rationale as probe_fs_params above: a builder can legitimately warn on
	# the success path (e.g. _build_f2fs's "dropped, not recognised" notice) as
	# well as on failure, and neither should inflate hpcp's exit code. Building is
	# also serial per partition, so truncating back to this mark is safe.
	mark = len(ERRORS)
	try:
		return builder(fs_params) or []
	except Exception as e:
		print(f"FS param build warning: Could not build {fs_type} mkfs parameters: {e}", file=sys.stderr)
		return []
	finally:
		del ERRORS[mark:]

def _strip_dash_o(args):
	"""
	Return `args` with a `-O <value>` pair removed, or None if `-O` is not present.

	-O is the only version-fragile flag shared across ext/btrfs/f2fs: an ext or
	btrfs -O value includes this branch's curated feature negations (see
	_EXT_CURATED_FEATURES / _BTRFS_CURATED_FEATURES below), and a single feature
	name the local mkfs does not recognise makes it reject the ENTIRE argument
	set - block size, inode size, -m, -i, FAT width and all - not just -O.
	_build_ext now drops names local mke2fs does not parse, so this fallback is
	the last resort for invalid *combinations* rather than unknown names
	(common leftover: e2fsprogs < 1.46/1.47, btrfs-progs < 6.1/6.7).
	"""
	stripped = []
	found = False
	i = 0
	while i < len(args):
		if args[i] == '-O' and i + 1 < len(args):
			found = True
			i += 2
			continue
		stripped.append(args[i])
		i += 1
	return stripped if found else None

def _run_mkfs_with_fallback(base_command, param_args, target_partition, fs_type):
	"""
	Run mkfs with mirrored source parameters, falling back to defaults if rejected.

	Mirrored parameters can be legitimately invalid on a resized destination (a
	1 KiB block size on a filesystem grown past 16 TiB, FAT32 on a partition too
	small for it). A rejected parameter set must degrade to a default filesystem,
	not abort the copy.

	Three tiers are attempted, in order, stopping at the first success:
	  1. The full mirrored parameter set, including -O if present.
	  2. If (1) failed and -O was present: the same parameters with the -O pair
	     removed. This is what recovers block size / inode size / -m / -i / FAT
	     width - the parameters that actually affect bootability and layout -
	     when the only problem is an -O feature name the local mkfs is too old
	     to know (see _strip_dash_o).
	  3. Bare mkfs defaults, no mirrored parameters at all.

	Args:
		base_command (list): The mkfs command without the target partition.
		param_args (list): Mirrored parameter arguments, possibly empty.
		target_partition (str): Partition to create the filesystem on.
		fs_type (str): Filesystem type, for messages.

	Returns:
		bool: True if the filesystem was created by any attempted tier.
	"""
	def _attempt(command):
		resolved = [_bin(command[0])] + list(command[1:])
		task = multiCMD.run_commands([resolved], timeout=COMMAND_TIMEOUT, max_threads=1, return_object=True)[0]
		return task.returncode, (task.stderr[-1].strip() if task.stderr else '')

	if param_args:
		rc, err = _attempt(list(base_command) + list(param_args) + [target_partition])
		if rc == 0:
			return True
		eprint(f"FS param warning: mkfs rejected mirrored {fs_type} parameters {' '.join(param_args)} on {target_partition}: {err}")
		stripped = _strip_dash_o(param_args)
		if stripped is not None:
			eprint(f"FS param warning: Retrying {fs_type} on {target_partition} with -O dropped, keeping the remaining mirrored parameters.")
			rc, err = _attempt(list(base_command) + list(stripped) + [target_partition])
			if rc == 0:
				return True
			eprint(f"FS param warning: mkfs still rejected {fs_type} parameters {' '.join(stripped)} on {target_partition} after dropping -O: {err}")
		eprint(f"FS param warning: Retrying with {fs_type} defaults. The destination filesystem will not match the source exactly.")
	rc, err = _attempt(list(base_command) + [target_partition])
	if rc != 0:
		eprint(f"Create fs error: Failed to create {fs_type} on {target_partition}: {err}")
		return False
	return True

# Features mke2fs may enable from mke2fs.conf regardless of the source. A plain
# -O list is *merged* with those defaults, so every curated feature the source
# lacks has to be negated explicitly or it silently comes back.
_EXT_CURATED_FEATURES = ('has_journal', 'ext_attr', 'resize_inode', 'dir_index', 'filetype', 'extent',
						 '64bit', 'flex_bg', 'metadata_csum', 'metadata_csum_seed', 'sparse_super',
						 'large_file', 'huge_file', 'dir_nlink', 'extra_isize', 'orphan_file',
						 'fast_commit', 'casefold', 'project', 'quota', 'verity', 'encrypt',
						 'bigalloc', 'inline_data', 'ea_inode', 'mmp', 'stable_inodes', 'uninit_bg',
						 'sparse_super2', 'meta_bg')
# Runtime state, not creation parameters. Never hand these to mke2fs.
_EXT_RUNTIME_FEATURES = {'needs_recovery', 'orphan_present', 'has_snapshot', 'journal_dev', 'shared_blocks'}

# Local mke2fs -O name -> bool. Unknown names (including ^negations of features
# this e2fsprogs has never heard of) make mke2fs reject the entire option set.
_EXT_MKFS_FEATURE_KNOWN = {}

def _ext_mkfs_accepts(option_sets):
	"""Run `mke2fs -n` on /dev/null once per -O argument (8 at a time): True unless mke2fs rejects exactly that argument
	('Invalid filesystem option set: <it>', in the C locale; mke2fs.conf has the same words for a bad feature of its
	own, and any other outcome says nothing against the names). MKE2FS_CONFIG=/dev/null, so no stanza of the host's
	mke2fs.conf (a 256-block device is a `floppy`) can put its own features in the way. Never a path to make:
	e2fsprogs 1.45.x-1.46.2 create the regular file they are given before they parse -O."""
	commands = [[_bin('mkfs'), '-t', 'ext4', '-n', '-F', '-O', option_set, os.devnull, '256'] for option_set in option_sets]
	tasks = multiCMD.run_commands(commands, timeout=COMMAND_TIMEOUT, max_threads=8, return_object=True, quiet=True,
		extra_env=dict(_C_LOCALE, MKE2FS_CONFIG=os.devnull))
	return [f"Invalid filesystem option set: {option_set}" not in [line.strip() for line in task.stdout + task.stderr]
		for task, option_set in zip(tasks, option_sets)]

def _ext_mkfs_probe_features(names):
	"""Ask local mke2fs whether each -O feature name parses, and cache the answers. One unknown name (a negation of a
	feature this e2fsprogs has never heard of too: ^orphan_file on 1.45) makes mke2fs reject the whole list, and it
	never says which, so all names go in one run, and only when that is rejected, one run per name. A probe that
	cannot run fails open (known), so a missing mkfs does not strip a usable -O list."""
	todo = [n for n in dict.fromkeys(names) if n and n not in _EXT_MKFS_FEATURE_KNOWN]
	if not todo:
		return
	try:
		verdicts = [True] * len(todo) if _ext_mkfs_accepts([','.join(todo)])[0] else _ext_mkfs_accepts(todo)
	except Exception:
		verdicts = [True] * len(todo)
	_EXT_MKFS_FEATURE_KNOWN.update(zip(todo, verdicts))

def _probe_ext(device):
	"""Read ext2/3/4 geometry and features from dumpe2fs."""
	params = {}
	for line in run_command_in_multicmd_with_path_check(['dumpe2fs', '-h', device], quiet=True, extra_env=_C_LOCALE):
		key, sep, value = line.partition(':')
		if not sep:
			continue
		key = key.strip().lower()
		value = value.strip()
		if key == 'filesystem features':
			params['features'] = value.split()
		elif key == 'block size':
			params['block_size'] = int(value)
		elif key == 'inode size':
			params['inode_size'] = int(value)
		elif key == 'inode count':
			params['inode_count'] = int(value)
		elif key == 'block count':
			params['block_count'] = int(value)
		elif key == 'reserved block count':
			params['reserved_block_count'] = int(value)
	return params

def _build_ext(params):
	"""Translate probed ext parameters into mke2fs arguments."""
	args = []
	if params.get('block_size'):
		args.extend(['-b', str(params['block_size'])])
	if params.get('inode_size'):
		args.extend(['-I', str(params['inode_size'])])
	src_features = [f for f in params.get('features', []) if f not in _EXT_RUNTIME_FEATURES]
	if src_features:
		feature_opts = list(src_features) + ['^' + f for f in _EXT_CURATED_FEATURES if f not in src_features]
		_ext_mkfs_probe_features(
			opt[1:] if opt.startswith('^') else opt for opt in feature_opts)
		kept, dropped = [], []
		for opt in feature_opts:
			name = opt[1:] if opt.startswith('^') else opt
			if _EXT_MKFS_FEATURE_KNOWN.get(name, True):
				kept.append(opt)
			else:
				dropped.append(opt)
		if dropped:
			eprint(f"FS param warning: mke2fs does not recognise -O feature(s), dropping: {', '.join(dropped)}")
		if kept:
			args.extend(['-O', ','.join(kept)])
	block_count = params.get('block_count')
	block_size = params.get('block_size')
	inode_count = params.get('inode_count')
	if block_count and block_size and inode_count:
		# Mirror the inode ratio, never the absolute count: -ddr can resize the partition.
		args.extend(['-i', str(max(1024, (block_count * block_size) // inode_count))])
	reserved = params.get('reserved_block_count')
	if block_count and reserved is not None:
		args.extend(['-m', f"{reserved * 100.0 / block_count:.2f}"])
	return args

_FS_PARAM_PROBES.update({'ext2': _probe_ext, 'ext3': _probe_ext, 'ext4': _probe_ext})
_FS_MKFS_BUILDERS.update({'ext2': _build_ext, 'ext3': _build_ext, 'ext4': _build_ext})

_XFS_RO_MOUNT_OPTIONS = 'ro,nouuid,norecovery'

# $1 mount, $2 xfs_info, $3 device, $4 mount point (see _probe_xfs). rprivate first: the namespace starts out sharing
# the host's mounts, and this one must not reach it.
_XFS_NAMESPACE_PROBE = '"$1" --make-rprivate / && "$1" -o ' + _XFS_RO_MOUNT_OPTIONS + ' "$3" "$4" && exec "$2" "$4"'

def _probe_xfs(device):
	"""
	Read xfs geometry and features from xfs_info.

	xfs_info groups values into sections (meta-data / data / naming / log /
	realtime) and reuses key names across them - `bsize` is the block size under
	`data` but the directory block size under `naming` - so values are bucketed
	by section rather than flattened.
	xfs_info of xfsprogs 4.5 (EL7) reads a mounted filesystem only: one it prints nothing for is mounted read-only
	without log recovery (nothing is written), for the moment it takes, in a mount namespace of its own. The mount
	is then the kernel's to clean up (whatever ends the probe, Ctrl-C and SIGKILL included), nothing else on the
	system sees it, and nothing holds the superblock after the probe: a host mount that a process kept busy and that
	was taken off with umount -l left the superblock alive, and the next mount of the device shared it, with no log
	recovery.
	"""
	params = {}
	section = ''
	lines = run_command_in_multicmd_with_path_check(['xfs_info', device], quiet=True, extra_env=_C_LOCALE)
	if not lines and check_path('xfs_info'):
		mount_point = tempfile.mkdtemp()
		try:
			# device and mount_point are arguments of the script, never part of it; mount and xfs_info are the ones hpcp finds
			lines = run_command_in_multicmd_with_path_check(['unshare', '-m', 'sh', '-c', _XFS_NAMESPACE_PROBE, 'sh',
				_bin('mount'), _bin('xfs_info'), device, mount_point], quiet=True, extra_env=_C_LOCALE)
		finally:
			try:
				os.rmdir(mount_point)
			except OSError:
				pass
	for line in lines:
		if not line.strip():
			continue
		if not line[0].isspace():
			section = line.split('=')[0].strip()
		if not section:
			continue
		bucket = params.setdefault(section, {})
		for token in line.replace(',', ' ').split():
			key, sep, value = token.partition('=')
			if key and sep and value:
				bucket[key] = value
	return params

def _build_xfs(params):
	"""Translate probed xfs parameters into mkfs.xfs arguments."""
	meta = params.get('meta-data', {})
	data = params.get('data', {})
	naming = params.get('naming', {})
	args = []
	if data.get('bsize'):
		args.extend(['-b', 'size=' + data['bsize']])
	if meta.get('sectsz'):
		args.extend(['-s', 'size=' + meta['sectsz']])
	inode_opts = []
	if meta.get('isize'):
		inode_opts.append('size=' + meta['isize'])
	for key in ('sparse', 'projid32bit', 'nrext64'):
		if key in meta:
			inode_opts.append(f'{key}={meta[key]}')
	if data.get('imaxpct'):
		inode_opts.append('maxpct=' + data['imaxpct'])
	if inode_opts:
		args.extend(['-i', ','.join(inode_opts)])
	naming_opts = []
	if naming.get('bsize'):
		naming_opts.append('size=' + naming['bsize'])
	if 'ftype' in naming:
		naming_opts.append('ftype=' + naming['ftype'])
	if naming_opts:
		args.extend(['-n', ','.join(naming_opts)])
	meta_opts = [f'{key}={meta[key]}' for key in ('crc', 'finobt', 'rmapbt', 'reflink', 'bigtime', 'inobtcount') if key in meta]
	if meta_opts:
		args.extend(['-m', ','.join(meta_opts)])
	# Log size and agcount are deliberately not mirrored: both scale with fs size.
	return args

_FS_PARAM_PROBES['xfs'] = _probe_xfs
_FS_MKFS_BUILDERS['xfs'] = _build_xfs

# btrfs superblock flag names -> the feature names mkfs.btrfs -O accepts.
# Flags with no mkfs equivalent (MIXED_BACKREF, BIG_METADATA, DEFAULT_SUBVOL,
# FREE_SPACE_TREE_VALID, COMPRESS_*) are intentionally absent and get dropped.
_BTRFS_FLAG_TO_MKFS = {
	'MIXED_GROUPS':     'mixed-bg',
	'EXTENDED_IREF':    'extref',
	'SKINNY_METADATA':  'skinny-metadata',
	'NO_HOLES':         'no-holes',
	'RAID56':           'raid56',
	'RAID1C34':         'raid1c34',
	'ZONED':            'zoned',
	'SIMPLE_QUOTA':     'squota',
	'FREE_SPACE_TREE':  'free-space-tree',
	'BLOCK_GROUP_TREE': 'block-group-tree',
}
_BTRFS_CURATED_FEATURES = tuple(sorted(set(_BTRFS_FLAG_TO_MKFS.values())))

def _probe_btrfs(device):
	"""Read btrfs geometry, checksum type and feature flags from the superblock."""
	params = {'incompat_flags': [], 'compat_ro_flags': []}
	current = None
	for line in run_command_in_multicmd_with_path_check(['btrfs', 'inspect-internal', 'dump-super', device], quiet=True, extra_env=_C_LOCALE):
		stripped = line.strip()
		if not stripped:
			continue
		fields = stripped.split()
		name = fields[0]
		if name in ('nodesize', 'sectorsize') and len(fields) > 1:
			params[name] = int(fields[1])
			current = None
		elif name == 'csum_type' and len(fields) > 2:
			params['csum_type'] = fields[2].strip('()')
			current = None
		elif name in ('incompat_flags', 'compat_ro_flags'):
			current = name
		elif current:
			# Flag blocks look like "( MIXED_BACKREF |" ... "  NO_HOLES )".
			token = stripped.strip('()| \t')
			if token and token.replace('_', '').isalnum() and token.upper() == token:
				params[current].append(token)
			if stripped.endswith(')'):
				current = None
		else:
			current = None
	return params

def _build_btrfs(params):
	"""Translate probed btrfs parameters into mkfs.btrfs arguments."""
	args = []
	if params.get('nodesize'):
		args.extend(['-n', str(params['nodesize'])])
	if params.get('sectorsize'):
		args.extend(['-s', str(params['sectorsize'])])
	if params.get('csum_type'):
		args.extend(['--csum', params['csum_type']])
	flags = list(params.get('incompat_flags', [])) + list(params.get('compat_ro_flags', []))
	if flags:
		src_features = {_BTRFS_FLAG_TO_MKFS[f] for f in flags if f in _BTRFS_FLAG_TO_MKFS}
		feature_opts = sorted(src_features) + ['^' + f for f in _BTRFS_CURATED_FEATURES if f not in src_features]
		args.extend(['-O', ','.join(feature_opts)])
	return args

_FS_PARAM_PROBES['btrfs'] = _probe_btrfs
_FS_MKFS_BUILDERS['btrfs'] = _build_btrfs

def _probe_vfat(device):
	"""
	Read FAT width and geometry.

	blkid -o export reports TYPE=vfat for FAT12, FAT16 and FAT32 alike, so the
	width has to come from blkid -p's VERSION field. Without it mkfs.vfat picks
	the width from the partition size and can turn a FAT32 EFI System Partition
	into FAT16 that firmware refuses to boot.
	"""
	params = {}
	for line in run_command_in_multicmd_with_path_check(['blkid', '-p', '-o', 'export', device], quiet=True, extra_env=_C_LOCALE):
		key, sep, value = line.partition('=')
		if sep and key.strip() == 'VERSION':
			version = value.strip().upper()
			if version.startswith('FAT') and version[3:].isdigit():
				params['fat_bits'] = int(version[3:])
	for line in run_command_in_multicmd_with_path_check(['fsck.fat', '-nv', device], quiet=True, extra_env=_C_LOCALE):
		fields = line.split()
		if not fields or not fields[0].isdigit():
			continue
		if 'bytes per logical sector' in line:
			params['sector_size'] = int(fields[0])
		elif 'bytes per cluster' in line:
			params['cluster_size'] = int(fields[0])
		elif 'reserved sectors' in line:
			params['reserved_sectors'] = int(fields[0])
		elif 'FATs,' in line and 'bit entries' in line:
			params['fat_count'] = int(fields[0])
			params.setdefault('fat_bits', int(fields[2]))
	return params

def _build_vfat(params):
	"""Translate probed FAT parameters into mkfs.vfat arguments."""
	args = []
	if params.get('fat_bits') in (12, 16, 32):
		args.extend(['-F', str(params['fat_bits'])])
	sector_size = params.get('sector_size')
	if sector_size:
		args.extend(['-S', str(sector_size)])
		cluster_size = params.get('cluster_size')
		if cluster_size and cluster_size >= sector_size:
			args.extend(['-s', str(cluster_size // sector_size)])
	if params.get('fat_count'):
		args.extend(['-f', str(params['fat_count'])])
	if params.get('reserved_sectors'):
		args.extend(['-R', str(params['reserved_sectors'])])
	return args

for _fat_alias in ('vfat', 'fat', 'fat12', 'fat16', 'fat32', 'msdos'):
	_FS_PARAM_PROBES[_fat_alias] = _probe_vfat
	_FS_MKFS_BUILDERS[_fat_alias] = _build_vfat
del _fat_alias

def _probe_ntfs(device):
	"""Read ntfs cluster and sector size from ntfsinfo."""
	params = {}
	for line in run_command_in_multicmd_with_path_check(['ntfsinfo', '-m', device], quiet=True, extra_env=_C_LOCALE):
		key, sep, value = line.partition(':')
		if not sep:
			continue
		key = key.strip().lower()
		value = value.strip()
		if key == 'cluster size' and value.isdigit():
			params['cluster_size'] = int(value)
		elif key == 'sector size' and value.isdigit():
			params['sector_size'] = int(value)
	return params

def _build_ntfs(params):
	"""Translate probed ntfs parameters into mkfs.ntfs arguments."""
	args = []
	if params.get('cluster_size'):
		args.extend(['-c', str(params['cluster_size'])])
	if params.get('sector_size'):
		args.extend(['-s', str(params['sector_size'])])
	return args

def _probe_exfat(device):
	"""Read exfat sector and cluster size from dump.exfat."""
	params = {}
	# Geometry only: under LC_ALL=C it prints a non-ASCII label as '?', so labels come from blkid.
	for line in run_command_in_multicmd_with_path_check(['dump.exfat', device], quiet=True, extra_env=_C_LOCALE):
		key, sep, value = line.partition(':')
		if not sep:
			continue
		key = key.strip().lower()
		value = value.strip()
		if key == 'bytes per sector' and value.isdigit():
			params['sector_size'] = int(value)
		elif key == 'cluster size' and value.isdigit():
			params['cluster_size'] = int(value)
	return params

def _build_exfat(params):
	"""Translate probed exfat parameters into mkfs.exfat arguments."""
	args = []
	if params.get('sector_size'):
		args.extend(['-s', str(params['sector_size'])])
	if params.get('cluster_size'):
		args.extend(['-c', str(params['cluster_size'])])
	return args

# f2fs superblock feature names dump.f2fs reports that differ from the name
# mkfs.f2fs -O expects for the same feature. Confirmed via a live round-trip:
# `mkfs.f2fs -O quota` produces a superblock dump.f2fs reports as `quota_ino`;
# feeding `quota_ino` straight back to `mkfs.f2fs -O` is rejected with
# "Error: Wrong features quota_ino".
_F2FS_FLAG_TO_MKFS = {'quota_ino': 'quota'}

# Feature names mkfs.f2fs -O actually accepts, per `man mkfs.f2fs` / mkfs.f2fs's
# own usage text (f2fs-tools 1.16.0) and confirmed live: `mkfs.f2fs -O <all of
# these, comma separated>` exits 0. Anything dump.f2fs reports that isn't in
# here (e.g. `blkzoned`, a zoned-device property rather than an -O feature) is
# dropped rather than passed through, since an unrecognised -O name makes
# mkfs.f2fs reject the whole argument set - geometry included.
_F2FS_CURATED_FEATURES = (
	'encrypt', 'extra_attr', 'project_quota', 'inode_checksum', 'flexible_inline_xattr',
	'quota', 'inode_crtime', 'lost_found', 'verity', 'sb_checksum', 'casefold', 'compression',
)

# mkfs.f2fs enables no features by default and has no negation syntax, so the
# source's feature list is applied additively rather than as a delta.
def _probe_f2fs(device):
	"""Read f2fs geometry and features from dump.f2fs."""
	params = {}
	for line in run_command_in_multicmd_with_path_check(['dump.f2fs', '-d', '1', device], quiet=True, extra_env=_C_LOCALE):
		if 'superblock features' in line:
			names = line.rpartition(':')[2]
			params['features'] = [n.strip() for n in names.replace(',', ' ').split() if n.strip()]
			continue
		fields = line.split()
		if not fields or '[' not in line or ':' not in line:
			continue
		if fields[0] not in ('log_sectorsize', 'segs_per_sec', 'secs_per_zone'):
			continue
		value = line.rpartition(':')[2].strip().rstrip(']').strip()
		if value.isdigit():
			params[fields[0]] = int(value)
	return params

def _build_f2fs(params):
	"""Translate probed f2fs parameters into mkfs.f2fs arguments."""
	args = []
	if params.get('log_sectorsize'):
		args.extend(['-w', str(1 << params['log_sectorsize'])])
	if params.get('segs_per_sec'):
		args.extend(['-s', str(params['segs_per_sec'])])
	if params.get('secs_per_zone'):
		args.extend(['-z', str(params['secs_per_zone'])])
	kept, dropped = [], []
	for name in params.get('features') or []:
		mapped = _F2FS_FLAG_TO_MKFS.get(name, name)
		if mapped in _F2FS_CURATED_FEATURES:
			kept.append(mapped)
		else:
			dropped.append(name)
	if dropped:
		eprint(f"FS param warning: f2fs feature(s) not recognised by mkfs.f2fs -O, dropping: {', '.join(dropped)}")
	if kept:
		args.extend(['-O', ','.join(kept)])
	return args

_FS_PARAM_PROBES.update({'ntfs': _probe_ntfs, 'exfat': _probe_exfat, 'f2fs': _probe_f2fs})
_FS_MKFS_BUILDERS.update({'ntfs': _build_ntfs, 'exfat': _build_exfat, 'f2fs': _build_f2fs})

def _probe_udf(device):
	"""Read udf block size and revision from udfinfo."""
	params = {}
	# Geometry only: under LC_ALL=C it prints a non-ASCII label as '?', so labels come from blkid.
	for line in run_command_in_multicmd_with_path_check(['udfinfo', device], quiet=True, extra_env=_C_LOCALE):
		key, sep, value = line.partition('=')
		if not sep:
			continue
		key = key.strip()
		value = value.strip()
		if key == 'blocksize' and value.isdigit():
			params['block_size'] = int(value)
		elif key == 'udfrev' and value:
			params['udfrev'] = value
	return params

def _build_udf(params):
	"""Translate probed udf parameters into mkudffs arguments."""
	args = []
	if params.get('block_size'):
		args.append('--blocksize=' + str(params['block_size']))
	if params.get('udfrev'):
		args.append('--udfrev=' + params['udfrev'])
	return args

def _probe_reiserfs(device):
	"""Read reiserfs block size, on-disk format and hash from debugreiserfs."""
	params = {}
	for line in run_command_in_multicmd_with_path_check(['debugreiserfs', device], quiet=True, extra_env=_C_LOCALE):
		stripped = line.strip()
		if stripped.lower().startswith('blocksize:'):
			value = stripped.partition(':')[2].strip()
			if value.isdigit():
				params['block_size'] = int(value)
		elif 'of format' in stripped:
			fields = stripped.split('of format')[1].split()
			if fields:
				params['fs_format'] = fields[0]
		elif 'hash function' in stripped.lower() and '"' in stripped:
			params['hash_function'] = stripped.split('"')[1]
	return params

def _build_reiserfs(params):
	"""Translate probed reiserfs parameters into mkfs.reiserfs arguments."""
	args = []
	if params.get('block_size'):
		args.extend(['-b', str(params['block_size'])])
	if params.get('fs_format'):
		args.extend(['--format', params['fs_format']])
	if params.get('hash_function'):
		args.extend(['-h', params['hash_function']])
	return args

_FS_PARAM_PROBES.update({'udf': _probe_udf, 'reiserfs': _probe_reiserfs})
_FS_MKFS_BUILDERS.update({'udf': _build_udf, 'reiserfs': _build_reiserfs})

# minix superblock magic -> (version, max filename length). v1/v2 keep the magic
# at byte 16 of the superblock, v3 at byte 24.
_MINIX_MAGICS = {0x137F: (1, 14), 0x138F: (1, 30), 0x2468: (2, 14), 0x2478: (2, 30)}
_MINIX3_MAGIC = 0x4D5A

def _probe_hfsplus(device):
	"""
	Read the hfs+ allocation block size straight from the volume header.

	No fsck.hfsplus output reports it, but the volume header is at a fixed
	offset: signature at byte 1024 ('H+' / 'HX'), blockSize as a big-endian
	uint32 40 bytes into the header.
	"""
	with open(device, 'rb') as f:
		f.seek(1024)
		header = f.read(64)
	if len(header) < 44:
		return {}
	signature = struct.unpack_from('>H', header, 0)[0]
	if signature not in (0x482B, 0x4858):
		return {}
	block_size = struct.unpack_from('>I', header, 40)[0]
	return {'block_size': block_size} if block_size else {}

def _build_hfsplus(params):
	"""Translate probed hfs+ parameters into mkfs.hfsplus arguments."""
	if params.get('block_size'):
		return ['-b', str(params['block_size'])]
	return []

def _probe_minix(device):
	"""Read the minix filesystem version and filename length from the superblock."""
	with open(device, 'rb') as f:
		f.seek(1024)
		superblock = f.read(64)
	if len(superblock) < 32:
		return {}
	magic = struct.unpack_from('<H', superblock, 16)[0]
	if magic in _MINIX_MAGICS:
		version, name_length = _MINIX_MAGICS[magic]
		return {'fs_version': version, 'name_length': name_length}
	if struct.unpack_from('<H', superblock, 24)[0] == _MINIX3_MAGIC:
		return {'fs_version': 3, 'name_length': 60}
	return {}

def _build_minix(params):
	"""
	Translate probed minix parameters into mkfs.minix arguments.

	mkfs.minix exposes no block size option, so a v3 block size cannot be
	mirrored; version and filename length are what it accepts.
	"""
	args = []
	version = params.get('fs_version')
	if version in (1, 2, 3):
		args.append(f'-{version}')
	if version in (1, 2) and params.get('name_length') in (14, 30):
		args.extend(['-n', str(params['name_length'])])
	return args

_FS_PARAM_PROBES.update({'hfsplus': _probe_hfsplus, 'hfs': _probe_hfsplus, 'minix': _probe_minix})
_FS_MKFS_BUILDERS.update({'hfsplus': _build_hfsplus, 'hfs': _build_hfsplus, 'minix': _build_minix})

# Deliberately not registered, with reasons:
#   jfs   - mkfs.jfs exposes no geometry options; block size is fixed at 4096.
#   bfs, ufs, swap - mkfs/newfs/mkswap expose nothing worth mirroring, and the
#                    on-disk headers carry no creation parameters we can act on.
#   zfs, cramfs, iso9660 - hpcp already declines to create these.
# Unregistered types fall through probe_fs_params/build_mkfs_params to {} / [],
# which is exactly today's default-mkfs behaviour.

def fix_fs(target_partition, fs_type=None):
	"""
	Fix the file system errors on the specified target partition.

	Args:
		target_partition (str): The target partition to fix.
		fs_type (str, optional): The file system type of the target partition. If not provided, it will be determined automatically.

	Returns:
		bool: True if the file system errors are fixed successfully, False otherwise.
	"""
	try:
		if not fs_type:
			fs_type = get_fs_type(target_partition)
		if fs_type in _FS_FIX_COMMANDS:
			run_command_in_multicmd_with_path_check(_FS_FIX_COMMANDS[fs_type] + [target_partition], strict=False)
		elif fs_type in _FS_FIX_UNSUPPORTED:
			eprint(f"Cannot fix {fs_type} file system. Skipping.")
		else:
			eprint(f"Not supported fs for fixing: File system {fs_type} not supported.")
			return False
	except Exception as e:
		eprint(f"Fix fs Error: Exception caught when trying to fix {target_partition} with {fs_type}: {e}")
		return False
	return True

def create_loop_device(image_path,read_only=False):
	"""
	Create a loop device for the image file. Every image a run attaches comes through here, and one it would write must not be
	attached already (_refuse_if_image_in_use).

	Args:
		image_path (str): The path to the image file.
		read_only (bool, optional): Whether to create the loop device in read-only mode. Defaults to False.

	Returns:
		str: The path to the created loop device.
	"""
	if not read_only:
		_refuse_if_image_in_use(image_path)
	image_path = os.path.join(os.curdir, image_path)  # a path, never an option to losetup
	if read_only:
		loop_device_dest = run_command_in_multicmd_with_path_check(["losetup", '--partscan', '--find', '--show', '--read-only', image_path],strict=True)[0].strip()
	else:
		loop_device_dest = run_command_in_multicmd_with_path_check(["losetup", '--partscan', '--find', '--show', image_path],strict=True)[0].strip()
	#run_command_in_multicmd_with_path_check(f'partprobe {loop_device_dest}')
	print(f"Loop device {loop_device_dest} created.")
	return loop_device_dest

def get_target_partition(image, partition_name):
	"""
	Gets the device path for a specific partition within an image file or block device.
	
	This function handles both regular image files and block devices. If the input is an
	image file, it creates a loop device first. It then identifies all partitions and
	returns the path to the partition that matches the given partition name.
	The partitions are the rows of lsblk whose parent is the disk, with full paths (see _lsblk_disk_rows): a
	device stacked on a partition, or that device's own partitions, such as a dm-linear device on partition 1 named
	hpcp-holder-2, is never matched as partition 2.
	
	Args:
		image (str): Path to the disk image file or block device
		partition_name (str): Name or suffix of the target partition to find
		
	Returns:
		tuple: A tuple containing:
			- str: Path to the target partition (e.g., '/dev/loop0p1')
			- str or None: Path to the loop device if one was created, otherwise None
			
	Note:
		If the image is not a block device, a loop device will be created using
		the create_loop_device function and will need to be cleaned up by the caller.
	"""
	loop_device = None
	if not pathlib.Path(image).resolve().is_block_device():
		loop_device = create_loop_device(image)
		image = loop_device
	# Need to get a partition path for mkfs
	_, partitions = _lsblk_disk_rows(image, 'NAME')
	return _partition_node([row[0] for row in partitions], partition_name), loop_device

def _partition_node(nodes, number):
	"""The one of a disk's partition nodes (get_partitions') that is partition number's, '' when there is none: its name ends in
	the number, with no other digit before it (sda1 is partition 1's, sda11 is not)."""
	return next((node for node in nodes if re.search('(?<![0-9])' + re.escape(number) + '$', node)), '')

@functools.lru_cache(maxsize=None)
def get_partition_details(device, partition,sector_size=512, identity=True):
	"""
	Retrieves detailed information about a specific partition on a device.

	This function gathers partition information including GUID codes, partition names,
	attributes, filesystem type, UUID, label, and size using tools like sgdisk and blkid.

	Args:
		device (str): Path to the device containing the partition (e.g., '/dev/sda').
		partition (str): The partition number or identifier (e.g., '1' for first partition).
		sector_size (int, optional): Sector size in bytes. Defaults to 512.
		identity (bool, optional): False reads the GPT entry only (one sgdisk call): no partition lookup, blkid or
			fs-params probe; read_disk_layout probes the settled device itself.

	Returns:
		dict: A dictionary containing partition details with the following keys:
			- 'partition_guid_code': The GUID code identifying the partition type.
			- 'unique_partition_guid': The unique GUID identifying this specific partition.
			- 'partition_name': The name of the partition if available.
			- 'partition_attrs': Attribute flags for the partition.
			- 'fs_type': The filesystem type (e.g., 'ext4', 'ntfs').
			- 'fs_uuid': The UUID of the filesystem.
			- 'fs_label': The filesystem label if available.
			- 'size': Size of the partition in bytes.
			- 'fs_params': Probed source filesystem creation parameters used for
				mirroring in dd mode (see probe_fs_params). Empty dict when
				fs_type is unknown, MIRROR_FS_PARAMS is False, or probing failed.

	Notes:
		- This function uses external tools (sgdisk, blkid) and requires appropriate permissions.
		- If the device is an image file, a loop device is temporarily created and then detached.
	"""
	# Get the partition info from the source
	result = run_command_in_multicmd_with_path_check(["sgdisk", '--info='+partition, device],strict=True,extra_env=_C_LOCALE)
	rtnDic = {'partition_guid_code': '', 'unique_partition_guid': '', 'partition_name': '', 'partition_attrs': '', 'fs_type': '', 'fs_uuid': '', 'fs_label': '', 'size': 0, 'fs_params': {}}
	for line in result:
		# Each field is matched at the start of its line: a GPT name may hold another field's label ('guid code: x').
		field = line.strip().lower()
		if field.startswith("partition guid code:"):
			rtnDic['partition_guid_code'] = line.split(":")[1].split()[0].strip()
		elif field.startswith("partition unique guid:"):
			rtnDic['unique_partition_guid'] = line.split(":")[1].strip()
		elif field.startswith("partition name:"):
			# sgdisk prints the name raw between quotes, a quote inside it included: everything between the first
			# and the last quote, spaces kept.
			first, last = line.find("'"), line.rfind("'")
			rtnDic['partition_name'] = line[first + 1:last] if last > first else ''
		elif field.startswith("attribute flags:"):
			rtnDic['partition_attrs'] = line.split(":")[1].strip()
		elif field.startswith('partition size:'):
			rtnDic['size'] = int(line.split(':')[1].split()[0].strip()) * int(sector_size)
	# Also get the fs type, use parted
	# result = run_command_in_multicmd_with_path_check(f"parted --machine --script {device} print")
	# for line in result:
	# 	if line.startswith(partition):
	# 		rtnDic['fs_type'] = line.split(':')[4].strip()
	# 		return rtnDic
	if not identity:
		return rtnDic
	# Get the fs type and uuid, use blkid
	target_partition, loop_device = get_target_partition(device, partition)
	# The same exact, uncached probe disk patches use (_probe_identity): -o export mangled non-ASCII labels, and
	# 'LABEL' in line also matched LABEL_FATBOOT and cut a label at its first '='.
	if target_partition:
		rtnDic['fs_type'], rtnDic['fs_uuid'], rtnDic['fs_label'] = _probe_identity(target_partition)
	if rtnDic['fs_type'] and MIRROR_FS_PARAMS:
		rtnDic['fs_params'] = probe_fs_params(target_partition, rtnDic['fs_type'])
	if loop_device:
		run_command_in_multicmd_with_path_check(["losetup", '--detach', loop_device])
	return rtnDic

@functools.lru_cache(maxsize=None)
def get_partition_infos(device, identity=True):
	"""
	Extracts detailed partition information from a specified block device.
	
	This function parses the output of the 'sgdisk --print' command to gather 
	information about partitions on the device, including disk size, identifier, 
	sector size, and individual partition details.
	
	Args:
		device (str): Path to the block device (e.g., '/dev/sda').
		identity (bool, optional): Passed on to get_partition_details. True (the -dd copy) also probes each
			partition's filesystem type, UUID, label and mkfs parameters; False reads the GPT entries alone, one
			sgdisk call per partition (read_disk_layout probes the settled partitions itself).
		
	Returns:
		dict: A dictionary containing disk and partition information with the following structure:
			{
				'disk_name': {
					'size': int,             # Total disk size in bytes
					'disk_identifier': str,   # Disk UUID/identifier
					'sector_size': int        # Sector size in bytes
				},
				'partition_number': {         # Partition details from get_partition_details()
					...
				},
				...
			}
	
	Note:
		This function depends on 'run_command_in_multicmd_with_path_check' and 'get_partition_details'.
	"""
	# partitions = run_command_in_multicmd_with_path_check(f"lsblk -nbl -o NAME,SIZE {device}")
	# partition_info = {part.split()[0]: int(part.split()[1]) for part in partitions}
	partitions = run_command_in_multicmd_with_path_check(["sgdisk", '--print', device],strict=True,extra_env=_C_LOCALE)
	line = partitions.pop(0)
	partition_info = {}
	disk_size_sector = 0
	disk_identifier = ''
	sector_size = 512
	disk_name = ''
	while not line.lower().startswith('number'):
		if line.lower().startswith('disk') and not line.lower().startswith('disk identifier') and 'sectors' in line:
			disk_size_sector = int(line.rpartition(':')[2].split()[0])
			disk_name = line.split()[1].strip(':')
		elif 'sector size' in line.lower():
			sector_size = int(line.rpartition(':')[2].split()[0].partition('/')[0])
		elif 'disk identifier' in line.lower():
			disk_identifier = line.rpartition(':')[2].strip()
		line = partitions.pop(0)
	partition_info[disk_name] = {'size': disk_size_sector*sector_size, 'disk_identifier': disk_identifier, 'sector_size': sector_size}
	for part in partitions:
		if not part or not part.strip() or len(part.split()) < 4 or part.lower().startswith('error'):
			continue
		part = part.split()
		partition_info[part[0]] = get_partition_details(device, part[0], sector_size, identity)
	return partition_info

_BTRFS_TEMP_FSID_FEATURE = '/sys/fs/btrfs/features/temp_fsid'

def _btrfs_temp_fsid_supported():
	"""True when the kernel's btrfs has temp-fsid: it can mount a second single-device btrfs whose fsid is already
	mounted (the static feature file exists; like rmdir_subvol it reads 0)."""
	return os.path.exists(_BTRFS_TEMP_FSID_FEATURE)

def write_partition_info(image, partition_infos, partition_name):
	"""
	Writes partition information to a specified partition within a disk image.
	
	This function handles the configuration of partition attributes, GUID codes,
	unique GUIDs, and file system creation. It supports various file systems including
	ext2/3/4, btrfs, xfs, f2fs, ntfs, fat/vfat variants, exfat, hfs/hfsplus, udf, jfs,
	reiserfs, and others.
	
	Args:
		image (str): Path to the disk image file to be modified.
		partition_infos (dict): Dictionary containing partition configuration details.
			Expected keys for the specified partition_name:
			- 'partition_guid_code': GUID type code for the partition.
			- 'unique_partition_guid': Unique GUID for the partition.
			- 'partition_attrs': Hexadecimal string of partition attributes.
			- 'fs_type': File system type to create.
			- 'fs_label': Label for the file system.
			- 'fs_uuid': UUID for the file system.
			- 'partition_name': Name for the partition.
		partition_name (str): The partition identifier to be configured.
	
	Raises:
		Exception: If any error occurs during the partition information writing process.
	
	Note:
		Some file systems have limitations on setting labels or UUIDs, and appropriate
		warnings will be printed in these cases. Special handling is applied for read-only
		file systems like cramfs and iso9660.
	"""
	delayed_commands = []
	try:
		# Apply the GUID code, unique GUID, and attributes to the target
		if partition_infos[partition_name]['partition_guid_code']:
			run_command_in_multicmd_with_path_check(["sgdisk", '--typecode='+partition_name+':'+partition_infos[partition_name]['partition_guid_code'], image],strict=False)
		if partition_infos[partition_name]['unique_partition_guid']:
			run_command_in_multicmd_with_path_check(["sgdisk", '--partition-guid='+partition_name+':'+partition_infos[partition_name]['unique_partition_guid'], image],strict=False)
		if partition_infos[partition_name]['partition_attrs']:
			binary_attributes = bin(int(partition_infos[partition_name]['partition_attrs'], 16))[2:].zfill(64)[::-1]
			for i, bit in enumerate(binary_attributes):
				if bit == '1':
					run_command_in_multicmd_with_path_check(["sgdisk", f"--attributes={partition_name}:set:{i}", image],strict=False)
		if partition_infos[partition_name]['fs_type']:
			target_partition, loop_device = get_target_partition(image, partition_name)
			if not target_partition:
				eprint(f"Partition not found error: Cannot find partition {partition_name} in {image}.")
				# Callers do delayed_commands.extend(write_partition_info(...)), so this
				# must stay a list; a bare return turned a handled error into TypeError.
				return delayed_commands
			fs_type = partition_infos[partition_name]['fs_type']
			fs_label = partition_infos[partition_name]['fs_label']
			fs_uuid = partition_infos[partition_name]['fs_uuid']
			fs_params = partition_infos[partition_name].get('fs_params') or {}
			param_args = build_mkfs_params(fs_type, fs_params) if MIRROR_FS_PARAMS else []
			if param_args:
				print(f"Mirroring source {fs_type} parameters onto {target_partition}: {' '.join(param_args)}")
			if fs_type in ('ext4', 'ext3', 'ext2'):
				command = ['mkfs', '-t', fs_type]
				if fs_label:
					command.extend(['-L', fs_label])
				if fs_uuid:
					# UUID is delayed until after the copy so the live source and
					# the new dest do not share a UUID while both are mounted.
					# tune2fs -U on a metadata_csum filesystem (default ext4)
					# refuses unless the fs has been freshly checked, and the
					# copy dirties the superblock, so e2fsck -f must run first.
					# These two delayed commands are an ordered pair; clean_up
					# runs remaining delayed commands serially.
					delayed_commands.extend(_fs_identity_commands(fs_type, target_partition, uuid=fs_uuid))
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			elif fs_type == 'btrfs':
				command = ['mkfs.btrfs']
				if fs_label:
					command.extend(['-L', fs_label])
				# Not delayed: btrfstune -U refuses a UUID the attached source carries; -U at mkfs needs temp_fsid to mount next to it.
				if fs_uuid and _btrfs_temp_fsid_supported():
					command.extend(['-U', fs_uuid])
				elif fs_uuid:
					print(f"Warning: this kernel cannot mount two btrfs filesystems with one UUID (no temp_fsid support); "
						f"{target_partition} gets a new btrfs UUID; set {fs_uuid} with btrfstune -U once no attached device carries {fs_uuid}", file=sys.stderr)
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			elif fs_type == 'xfs':
				command = ['mkfs.xfs']
				if fs_label:
					command.extend(['-L', fs_label])
				if fs_uuid:
					#command.extend(['-m', f'uuid={fs_uuid}'])
					delayed_commands.extend(_fs_identity_commands(fs_type, target_partition, uuid=fs_uuid))
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			elif fs_type == 'f2fs':
				command = ['mkfs.f2fs', '-f']
				if fs_label:
					command.extend(['-l', fs_label])
				if fs_uuid:
					command.extend(['-U', fs_uuid])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			elif fs_type == 'ntfs':
				command = ['mkfs.ntfs']
				if fs_label:
					command.extend(['-L', fs_label])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
				if fs_uuid:
					eprint("Cannot set fs uuid for ntfs: Skipping.")
			elif fs_type in ('fat32', 'fat16', 'fat12', 'fat', 'vfat', 'msdos'):
				command = ['mkfs.vfat']
				if fs_label:
					command.extend(['-n', fs_label])
				if fs_uuid:
					# cannot delay
					command.extend(['-i', fs_uuid.lower().replace('-','')])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			elif fs_type == 'exfat':
				command = ['mkfs.exfat']
				if fs_label:
					command.extend(['-L', fs_label])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
				if fs_uuid:
					#run_command_in_multicmd_with_path_check(["exfatlabel", '-i', target_partition, fs_uuid],strict=False)
					delayed_commands.extend(_fs_identity_commands(fs_type, target_partition, uuid=fs_uuid))
			elif fs_type in ('hfsplus', 'hfs'):
				command = [f'mkfs.{fs_type}']
				if fs_label:
					command.extend(['-v', fs_label])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
				if fs_uuid:
					eprint(f"Cannot set fs uuid for hfs: {fs_type}. Skipping.")
			elif fs_type == 'udf':
				# command += f" {target_partition}"
				command = ['mkudffs', '--media-type=hd']
				if fs_label:
					command.extend(['--label', fs_label])
				if fs_uuid:
					#command.extend(['--uuid', fs_uuid])
					delayed_commands.extend(_fs_identity_commands(fs_type, target_partition, uuid=fs_uuid))
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			elif fs_type == 'jfs':
				command = ['mkfs.jfs']
				if fs_label:
					command.extend(['-L', fs_label])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
				if fs_uuid:
					#run_command_in_multicmd_with_path_check(["jfs_tune", '-U', fs_uuid, target_partition],strict=False)
					delayed_commands.extend(_fs_identity_commands(fs_type, target_partition, uuid=fs_uuid))
			elif fs_type == 'reiserfs':
				command = ['mkfs.reiserfs']
				if fs_label:
					command.extend(['-l', fs_label])
				if fs_uuid:
					#command.extend(['-u', fs_uuid])
					delayed_commands.extend(_fs_identity_commands(fs_type, target_partition, uuid=fs_uuid))
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			elif fs_type == 'zfs':
				eprint("Cannot create zfs file system: ZFS file system should be created using zpool command.")
			elif fs_type == 'ufs':
				command = ['newfs', '-t']
				if fs_label:
					command.extend(['-L', fs_label])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
				if fs_uuid:
					eprint("Cannot set fs uuid for ufs: Skipping.")
			elif fs_type == 'bfs':
				command = ['mkfs.bfs']
				if fs_label:
					command.extend(['-F', fs_label, '-V', fs_label])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
				if fs_uuid:
					eprint("Cannot set fs uuid for bfs: Skipping.")
			elif fs_type == 'cramfs':
				eprint("Cannot create cramfs file system: cramfs is read-only file system. You should create one with mkfs.cramfs.")
			elif fs_type == 'minix':
				command = ['mkfs.minix']
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
				if fs_label:
					eprint("Cannot set fs label for minix: Skipping.")
				if fs_uuid:
					eprint("Cannot set fs uuid for minix: Skipping.")
			elif fs_type == 'iso9660':
				eprint("Cannot create iso9660 file system: iso9660 is read-only file system. You should create one with mkfs.iso9660.")
			elif fs_type == 'swap':
				command = ['mkswap']
				if fs_label:
					command.extend(['-L', fs_label])
				if fs_uuid:
					#command.extend(['-U', fs_uuid])
					delayed_commands.extend(_fs_identity_commands(fs_type, target_partition, uuid=fs_uuid))
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			elif fs_type == 'gpt':
				eprint("Skip creating gpt padding.")
			else:
				eprint(f"Not supported fs for creating: File system {fs_type} not currently supported by hpcp. Trying mkfs -t {fs_type} anyway...")
				command = ['mkfs', '-t', fs_type]
				if fs_label:
					command.extend(['-L', fs_label])
				if fs_uuid:
					command.extend(['-U', fs_uuid])
				_run_mkfs_with_fallback(command, param_args, target_partition, fs_type)
			if loop_device:
				#run_command_in_multicmd_with_path_check(["losetup", '--detach', loop_device])
				delayed_commands.append(['losetup', '--detach', loop_device])
		if partition_infos[partition_name]['partition_name']:
			run_command_in_multicmd_with_path_check(['sgdisk', f'--change-name={partition_name}:{partition_infos[partition_name]["partition_name"]}', image],strict=False)
	except Exception as e:
		eprint("Partition copy error: An error occurred while copying partition information:", e)
	return delayed_commands

def create_partition_table(image, partition_infos,sorted_partitions):
	"""Create a partition table in the image file that will match the source device and sort the partitions by size.

	Returns:
		tuple: (delayed_commands, loop_device). loop_device is the losetup device created for an
			image file, or None when image is already a block device. Caller owns the loop and
			must detach it (typically via loop_devices / clean_up); it is not queued for detach here.
	"""
	# Create a partition table in the image file
	run_command_in_multicmd_with_path_check(["sgdisk", '--clear', image])
	src_disk_path = sorted_partitions.pop()
	# set the disk identifier ( disk UUID )
	run_command_in_multicmd_with_path_check(["sgdisk", f'--disk-guid={partition_infos[src_disk_path]["disk_identifier"]}', image])
	# Create the filesystem, need to mount the image first if it is a image
	loop_device = None
	try:
		if not pathlib.Path(image).resolve().is_block_device():
			loop_device = create_loop_device(image)
			image = loop_device
		# Create the partitions
		delayed_commands = []
		for partition in sorted_partitions:
			start_sector = int(run_command_in_multicmd_with_path_check(["sgdisk", '--first-aligned-in-largest', image], extra_env=_C_LOCALE)[0].strip())
			end_sector = start_sector + int(partition_infos[partition]['size']/partition_infos[src_disk_path]['sector_size']) -1
			# Create the partition
			run_command_in_multicmd_with_path_check(["sgdisk", f'--new={partition}:{start_sector}:{end_sector}', image])
			# Copy the partition information
			delayed_commands.extend(write_partition_info(image, partition_infos,partition))
		# Fix the partition table
		run_command_in_multicmd_with_path_check(["sgdisk", '--verify', image])
		return delayed_commands, loop_device
	except Exception:
		# If setup fails after attaching a loop, detach it so the caller does not leak it.
		if loop_device:
			detach_loop_device(loop_device)
		raise

def resize_image(image_name, image_file_size):
	"""Resize the image file to the calculated size."""
	# use truncate to create a file if the image is not a block device
	if not pathlib.Path(image_name).resolve().is_block_device():
		image_file_size = format_bytes(image_file_size,to_int=True)
		try:
			run_command_in_multicmd_with_path_check(["truncate", f'--size={image_file_size}', image_name],strict=True)
		except Exception:
			# use python native method to allocate the space
			eprint("truncate not available, using python native method to allocate space")
			with open(image_name, 'wb') as f:
				f.seek(image_file_size-1)
				f.write(b'\0')

# Filesystem overhead reserved when sizing a -di dest image. Also the floor for
# -dis: an image smaller than this cannot hold a journal plus the copy.
_FS_IMAGE_SLAG = 50 * 1024 * 1024
_IMAGE_BLOCK = 4096

def _align_up(size, block=_IMAGE_BLOCK):
	"""Round size up to a multiple of block; already-aligned values are unchanged."""
	size = int(size or 0)
	if size <= 0:
		return 0
	return ((size + block - 1) // block) * block

def _split_dest_image_name(dest_image, index):
	"""Name for split volume `index` (0 is the original dest_image path)."""
	if index <= 0:
		return dest_image
	for suffix in ('.img', '.iso'):
		if dest_image.endswith(suffix):
			return dest_image[:-len(suffix)] + f'_{index}' + suffix
	return dest_image + f'_{index}'

def _plan_dest_images(init_size, dest_image_size=0):
	"""Plan how many -di images to create and how large each one is.

	Returns:
		tuple: (number_of_images, image_file_size). image_file_size is 4 KiB aligned.
	Raises:
		RuntimeError: dest_image_size is positive but too small to hold a filesystem.
	"""
	init_size = int(init_size or 0)
	needed = _align_up(int(1.05 * init_size + _FS_IMAGE_SLAG))
	dest_image_size = int(dest_image_size or 0)
	if dest_image_size <= 0:
		return 1, needed
	dest_image_size = _align_up(dest_image_size)
	if dest_image_size >= needed:
		return 1, dest_image_size
	if dest_image_size <= _FS_IMAGE_SLAG:
		raise RuntimeError(f"Destination image size too small: Estimated file system bloat size {format_bytes(_FS_IMAGE_SLAG)}B is larger than destination image size {format_bytes(dest_image_size)}B, exiting")
	# 50 MiB slag pads a *single* auto-sized image. Per split volume the journal
	# is much smaller; reserving 50 MiB on every piece over-counted volumes.
	usable = int(dest_image_size * 0.90) - (16 * 1024 * 1024)
	if usable <= 0:
		raise RuntimeError(f"Destination image size too small: Estimated file system bloat size {format_bytes(_FS_IMAGE_SLAG)}B is larger than destination image size {format_bytes(dest_image_size)}B, exiting")
	payload = max(int(1.05 * init_size), 1)
	number_of_images = (payload + usable - 1) // usable
	return max(number_of_images, 1), dest_image_size

def _apply_dis_to_dd_image(computed_size, dest_image_size, dest_path):
	"""Honor -dis for a -dd image-file destination.

	Block devices cannot be truncated to -dis, so they keep computed_size.
	A requested size below the packed partition layout cannot fit, so that
	is an error rather than a silent ignore.
	"""
	dest_image_size = int(dest_image_size or 0)
	if dest_image_size <= 0:
		return computed_size
	dest_image_size = _align_up(dest_image_size)
	dest_is_file = True
	if dest_path:
		try:
			if pathlib.Path(dest_path).exists() and pathlib.Path(dest_path).resolve().is_block_device():
				dest_is_file = False
		except Exception:
			dest_is_file = True
	if not dest_is_file:
		print(f"Ignoring dest_image_size {format_bytes(dest_image_size)}B: destination {dest_path} is a block device.")
		return computed_size
	if dest_image_size < computed_size:
		raise RuntimeError(f"Destination image size too small: Packed clone needs {format_bytes(computed_size)}B but dest_image_size is {format_bytes(dest_image_size)}B, exiting")
	print(f"Padding -dd destination image to dest_image_size {format_bytes(dest_image_size)}B (clone layout {format_bytes(computed_size)}B)")
	return dest_image_size

def is_device(path):
	mode = os.stat(path).st_mode
	return stat.S_ISCHR(mode) or stat.S_ISBLK(mode)

#%% -- Symbolic Links --
_LINKS_HAVE_KINDS = os.name == 'nt'  # a link to a directory is made as one (os.symlink's target_is_directory)

def _sync_tracked(source, landings, exclude):
	"""-lt: the directories that source, a link's target copied to landings, needs there, as a listed source's are given
	(_sync_implied_parents): those missing on the way that the link's own text names, and for a directory its tree, each with
	its source's owner, mode and xattrs before a file goes in. Returns the finish's records (finish_directories)."""
	records = []
	for landing in landings:
		missing = []
		above, below = os.path.dirname(source), os.path.dirname(landing)
		while not os.path.lexists(below) and os.path.basename(above) == os.path.basename(below):
			missing.append((above, below))
			above, below = os.path.dirname(above), os.path.dirname(below)
		for above, below in reversed(missing):
			records += _sync_directory(os.path.realpath(above) if os.path.islink(above) else above, [below])[3]
	if os.path.isdir(source) and not os.path.islink(source):
		records += sync_directories_serial_batch([(source, landings)], exclude=exclude)[1]
	return records

def _settle_link(base, name, st):
	"""Give the link just made at name in base (the door's result for its directory: _at) its source's owner and group (st, its
	lstat; as cp -a keeps them, _chown_like_cp) and times, on Linux with /proc: through a descriptor of it (O_PATH), and nothing
	where something else stands at the name by then. Elsewhere, and under -co, none are given; where they cannot be, the link
	is as it was made."""
	if not _PATH_FDS or CONTENT_ONLY:
		return
	with contextlib.suppress(OSError):
		fd = os.open(*_at(base, name), _CARRY_PATH_FLAGS, **_fd_of(base))
		try:
			now = os.fstat(fd)
			if stat.S_ISLNK(now.st_mode):
				path = '/proc/self/fd/%d' % fd  # leads to the link itself, and no further
				if (now.st_uid, now.st_gid) != (st.st_uid, st.st_gid):
					_chown_like_cp(path, st, base)
				os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
		finally:
			os.close(fd)

def create_sym_links(symLinks,exclude=None,link_tracking=False,link_dirs=None,_tracked=None,dir_records=None):
	"""Recreate symLinks ({src link: [dest paths]}). Returns a (target's destination path, target's source path, link's
	destination path) triple for each relative link whose target is excluded, and with link tracking (-lt) for each one
	whose target exists at the source (copied now or already there): -rme keeps those targets, except where the copy
	itself covers them (_kept_paths). link_dirs (a set, in a move): each directory a link was made in is added, for the
	move's directory fsyncs (_sync_moved_directories). Each link's directory goes through the door first (_dest_directory,
	nothing made), and the link already there, its removal, the test for what holds its place and the new link go relative
	to what the door holds. _tracked: the (target, its destinations) pairs link tracking already copied, or tried to, in this
	call and the nested ones it makes: each is copied once, so a target whose copy fails and that holds a link to itself
	(src/k/a/a -> ../a) is not tried again for each link the attempt finds in it, until Python's recursion limit.
	dir_records (a list, the run's directory records): each tracked target's directories are synced first (_sync_tracked), and
	their records added for the run's finish; None: not synced."""
	global RANDOM_DESTINATION_SELECTION, _BAR_DRAWN
	tracked_targets = set()
	_tracked = set() if _tracked is None else _tracked
	if len(symLinks) == 0:
		return tracked_targets
	nestedSymLinks = {}
	counter = 0
	print(f"\nFound Symbolic Links:   {len(symLinks)}")
	if link_tracking:
		print("Link tracking: copying the missing targets of relative links ...\n")
	#print(symLinks)
	start_time = time.monotonic()
	for src, dests in symLinks.items():
		_check_stop()
		# The door's answer for each destination's directory (none: missing, or refused, kept in refusals), each a dup (_kept):
		# a link whose target is tracked copies it (copy_files_serial) through the door while these are held. Closed below.
		bases, refusals = {}, {}
		try:
			src = os.path.normpath(src)
			dests = [os.path.normpath(d) for d in dests]
			if exclude and is_excluded(src,exclude):
				_line(f"{pformat(src)} is excluded, skipping...\n", sys.stdout)
				continue
			# Read before anything is removed: a link whose destination is the link itself (a list, a move onto its own
			# place) would be gone, and unreadable.
			linkedTargetFile = os.readlink(src)
			source_stat = os.lstat(src)
			for d in dests:
				if d in bases or d in refusals:
					continue  # a destination given twice is asked once (copy_file)
				try:
					bases[d] = _kept(_dest_directory(os.path.dirname(d), make=False, source_file=src))
				except _Refused as e:
					refusals[d] = e
				except OSError:
					pass  # a transient error is no missing directory: asked again where the link is made, looked at by its path meanwhile (9.87)
			def where(d):
				"""The directory d is looked at, and an old link there removed, in: the door's result, or its path where the door
				could not answer."""
				return bases[d] if d in bases else os.path.dirname(d)
			def look(d):
				"""What is at d now, by its name in what the door holds (lstat); None for nothing there."""
				if d in refusals or (d in bases and bases[d] is None):
					return None
				try:
					return os.lstat(*_at(where(d), os.path.basename(d)), **_fd_of(where(d)))
				except OSError:
					return None
			# Each entry is looked at when its turn comes, none kept across a removal (a destination given twice, or two spellings of
			# one directory, is one landing under two entries: the second meets what the first left): the link already there is its
			# own copy; another link there goes.
			kept = []
			for d in dests:
				st = look(d)
				if st is not None and stat.S_ISLNK(st.st_mode):
					if os.path.samestat(source_stat, st):
						continue
					os.remove(*_at(where(d), os.path.basename(d)), **_fd_of(where(d)))
				kept.append(d)
			dests = kept
			if not dests:
				continue
			# A real file or directory already at the link's path (in any dest: a file lives in one) keeps its place.
			occupied = next(((d, st) for d, st in ((d, look(d)) for d in dests) if st is not None), None)
			if occupied is not None:
				# An error, not a note: the destination does not match the source, and a move (-rm) must not go on.
				eprint(f"Failed to create symbolic link: {pformat(occupied[0])} is a {'directory' if stat.S_ISDIR(occupied[1].st_mode) else 'file'} "
					f"in the destination, skipping the link {pformat(src)}")
				continue
			# Determine if the link is a absolute link or relative link
			dest = ''
			# The link's target at the source (relative links); keep_target: its destination copy belongs to the copy (the
			# target exists at the source, with tracking) or is the copy of an excluded path, and -rme keeps it (_kept_paths).
			sourceLinkedFile = None
			keep_target = False
			if not os.path.isabs(linkedTargetFile):
				# Files are spread over the dests: a relative link goes where its target is, so that it resolves.
				# Looked at only where it decides something (several dests, tracking): a look at a target can wait on another mount.
				destLinkedFiles = [os.path.join(os.path.dirname(d), linkedTargetFile) for d in dests]
				if len(dests) > 1 or link_tracking:
					dest = next((d for d, destLinkedFile in zip(dests, destLinkedFiles) if os.path.exists(destLinkedFile)), '')
				# The target by the link's own spelling with '..' resolved, so -e patterns match it and the tracked tree;
				# used only when the kernel resolves the link to that same file (no '..' after a symlinked directory).
				linked = os.path.join(os.path.dirname(src), linkedTargetFile)
				sourceLinkedFile = os.path.normpath(linked)
				# Not copied, but an earlier copy of it in the destination is kept, as for any excluded path: with or
				# without tracking (an -e protects it either way).
				# (Whether it is a directory, which 'keep/' asks, is looked at with tracking only, which looks at it anyway.)
				excluded_target = bool(exclude) and _excluded_or_below(sourceLinkedFile, exclude,
					stop=os.path.commonpath([sourceLinkedFile, os.path.dirname(os.path.abspath(src))]),
					directory=link_tracking and os.path.isdir(sourceLinkedFile) and not os.path.islink(sourceLinkedFile))
				# Two realpath calls, so only when tracking or an excluded target needs it.
				through_symlinked_dir = bool(link_tracking or excluded_target) and os.pardir in linkedTargetFile.split(os.sep) and os.path.realpath(sourceLinkedFile) != os.path.realpath(linked)
				keep_target = excluded_target and not through_symlinked_dir
				if link_tracking:
					note = None
					if through_symlinked_dir:
						# Said always: an earlier copy at the spelled path is not kept for this link.
						_line(f"{pformat(src)} -> {pformat(linkedTargetFile)} goes through a symlinked directory: its target is not tracked\n")
					elif keep_target:
						note = f"{pformat(sourceLinkedFile)}, linked by {pformat(src)}, is excluded: not copying it"
					elif not os.path.exists(sourceLinkedFile):
						# A dangling link is copied as it is: a note, not an error (eprint would record any path with a ':').
						note = f"File {sourceLinkedFile} which is linked by {src} doesn't exist! \nSkipping copying original file..."
					else:
						keep_target = True
						if not dest:
							# we also copy the pointed file if the file doesn't exist; once (_tracked)
							destLinkedFiles = [os.path.normpath(destLinkedFile) for destLinkedFile in destLinkedFiles]
							key = (sourceLinkedFile, tuple(destLinkedFiles))
							if key not in _tracked:
								_tracked.add(key)
								if dir_records is not None:
									dir_records += _sync_tracked(sourceLinkedFile, destLinkedFiles, exclude)
								_, _ , rtnSymLinks , _ = copy_files_serial(sourceLinkedFile, destLinkedFiles,exclude=exclude)
								nestedSymLinks.update(rtnSymLinks)
							dest = next((d for d, destLinkedFile in zip(dests, destLinkedFiles) if os.path.lexists(destLinkedFile)), '')
					# Only worth saying when the target is not already at a destination (a copy would have been tried).
					if note and not dest:
						_line(note + '\n')
			while dests:
				if not dest:
					if RANDOM_DESTINATION_SELECTION:
						idx = random.randrange(len(dests))
					else:
						idx = 0
					dest = dests.pop(idx)
				elif dest in dests:
					dests.remove(dest)
				try:
					if dest in refusals:
						raise refusals.pop(dest)
					if bases.get(dest) is None:
						# The link's directory, made as a file's is (-nds, or a link reached through a linked directory, has none
						# yet); under -ncd, a missing one by its path, which the link's make meets.
						bases[dest] = _kept(_dest_directory(os.path.dirname(dest), make=not NO_CREATE_DIR, source_file=src))
					base = bases[dest] if bases[dest] is not None else os.path.dirname(dest)
					# Windows makes directory and file links apart (a relative target is resolved from the link's directory);
					# elsewhere the target is not looked at.
					os.symlink(linkedTargetFile, *_at(base, os.path.basename(dest)), target_is_directory=_LINKS_HAVE_KINDS and
						os.path.isdir(os.path.join(os.path.dirname(src), linkedTargetFile)), **_fd_of(base))
					_settle_link(base, os.path.basename(dest), source_stat)
					if link_dirs is not None:
						link_dirs.add(os.path.dirname(os.path.abspath(dest)))
					if keep_target:
						tracked_targets.add((os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(dest)), linkedTargetFile)),
							sourceLinkedFile, os.path.abspath(dest)))
					break
				except Exception as e:
					# Notes: only 'Failed to create symbolic link' below, when every destination failed, is the error.
					if isinstance(e, _Refused):
						_say_refused(e, f'the link {src}')
					_line(f'Could not create symbolic link from {linkedTargetFile} to {dest}\n')
					if dests:
						_line("Trying next destination...\n")
						dest = ''
						continue
					else:
						eprint("Failed to create symbolic link: All destinations failed, skipping...")
						break
			counter += 1
			# print the progress bar with the total count and the speed in F/s (none where the clock has not moved: Windows's
			# ticked every 15.6 ms before Python 3.13, and the first links made inside one tick divided by zero)
			prefix = f'{counter} Symbolic Links Created'
			elapsed = time.monotonic() - start_time
			suffix = f'{counter / elapsed:.2f} F/s' if elapsed > 0 else ''
			multiCMD.print_progress_bar(counter, len(symLinks), prefix=prefix, suffix=suffix)
			# Its line is open for the next frame, and an error line starts off it (_error_line), as the copy bar's: the frame at
			# the total ends it (9.96 kept no mark here, and an error landed on the frame).
			_BAR_DRAWN = counter < len(symLinks)
			# we catch the file name too long exception
		except OSError as e:
			eprint(f"""Create symlink os error:
Exception caught! Possibly file name too long!
{e}
{src} -> {dests}
Skipping...""")
			continue
		except Exception as e:
			eprint(f"""Create symlink general error:
Exception caught!
{e}
{src} -> {dests}
Skipping...""")
			continue
		finally:
			_close_bases(bases)


	endTime = time.monotonic()
	# A bar that did not reach its total (a link skipped) left its line open.
	_end_line()
	print(f"Time taken:             {endTime-start_time:0.4f} seconds")
	if len(nestedSymLinks) > 0:
		print(f"\nNested Symbolic Links:   {len(nestedSymLinks)}")
		tracked_targets |= create_sym_links(nestedSymLinks,exclude=exclude,link_tracking=link_tracking,link_dirs=link_dirs,_tracked=_tracked,
			dir_records=dir_records)
	return tracked_targets

#%% -- File list --
def _natural_key(text):
	"""Sort key splitting digit runs into ints. Odd positions of re.split are always ASCII digit runs."""
	return [int(part) if index % 2 else part.lower() for index, part in enumerate(re.split('([0-9]+)', text))]

def natural_sort(L):
	"""
	Sorts a list of strings naturally, considering both numeric and alphabetic characters.

	Args:
		L (list): The list of strings to be sorted.

	Returns:
		list: The sorted list of strings.

	Examples:
		>>> natural_sort(['file10.txt', 'file2.txt', 'file1.txt'])
		['file1.txt', 'file2.txt', 'file10.txt']
	"""
	return sorted(L, key=_natural_key)

#%% -- Format --
def format_bytes(size, use_1024_bytes=None, to_int=False, to_str=False,str_format='.2f'):
	"""
	Format the size in bytes to a human-readable format or vice versa.
	From hpcp: https://github.com/yufei-pan/hpcp

	Args:
		size (int or str): The size in bytes or a string representation of the size.
		use_1024_bytes (bool, optional): Whether to use 1024 bytes as the base for conversion. If None, it will be determined automatically. Default is None.
		to_int (bool, optional): Whether to convert the size to an integer. Default is False.
		to_str (bool, optional): Whether to convert the size to a string representation. Default is False.
		str_format (str, optional): The format string to use when converting the size to a string. Default is '.2f'.

	Returns:
		int or str: The formatted size based on the provided arguments.

	Examples:
		>>> format_bytes(1500, use_1024_bytes=False)
		'1.50 K'
		>>> format_bytes('1.5 GiB', to_int=True)
		1610612736
		>>> format_bytes('1.5 GiB', to_str=True)
		'1.50 Gi'
		>>> format_bytes(1610612736, use_1024_bytes=True, to_str=True)
		'1.50 Gi'
		>>> format_bytes(1610612736, use_1024_bytes=False, to_str=True)
		'1.61 G'
	"""
	return multiCMD.format_bytes(size, use_1024_bytes=use_1024_bytes, to_int=to_int, to_str=to_str,str_format=str_format)

# A size as hpcp takes one, in ASCII only: a number (at most 27 digits before a point, as a 28th makes it 1000Y or more and a
# few hundred overflow the converter's float; a leading + or -, and a point at either end, are number syntax), then a unit or
# none: a letter K to Y (1000s; an i after it for 1024s), a B at the end. The text is judged here, by hpcp's own rule, before
# the run touches anything, and converted once: multiCMD's format_bytes answers what it cannot read with a 0, a None or a
# message, by version, and reads the front of a text with anything after it (hpcp took `-ddr one` for a 0-byte partition and
# wiped the destination's partition table, and `-L 5foo` ended in a TypeError at the first progress bar).
_SIZE_TEXT = re.compile(r'([+-]?)(\d{1,27}(?:\.\d*)?|\.\d+)(\s*(?:[kmgtpezy]i?)?b?)', re.IGNORECASE | re.ASCII)
# A rate written as one (-L 10MB/s, -F 100/sec): the /s says nothing more. It starts at the slash, so a long run of blanks
# costs one pass (a leading \s* tried again from every blank: 19 s for 128 KiB of them); the blanks before it go by rstrip.
_PER_SECOND = re.compile(r'/\s*s(?:ec(?:ond)?)?\Z', re.IGNORECASE | re.ASCII)
# The first size that is too large, 1000 Y: the units end at Y, and the progress bar has no label for more (a KeyError at its
# first frame, from 1024 Yi for -L and from 1000 Y for -F).
_SIZE_END = 1000 ** 9
# What -L, -F and -dis do with a value that holds no number, as before 9.92: no limit and no split. -ddr is not here: each of
# its sizes sets a partition.
_WITHOUT_A_SIZE = {'-L': 'no rate limit', '-F': 'no rate limit', '-dis': 'no split'}

def _read_size(option, value):
	"""One size option's value as (its size in whole bytes or files, or None when unset; a note to print; what is wrong with
	it): at most one of the last two. Unset is None or False. A text that holds a digit is a number: it is a size by _SIZE_TEXT
	(surrounding blanks dropped, and for a rate a /s or /sec at its end), or it is wrong. A number is a size when it is finite.
	For -L, -F and -dis a text with no digit (an empty one, a word), a negative number and a size below 1 mean no limit and no
	split, with a note that says so; a size of _SIZE_END or more and, for -ddr, everything that is not a size above 0 are wrong."""
	without = _WITHOUT_A_SIZE.get(option)
	no_size = f"{option} {value!r} is not a size (a number and an optional unit, such as {'512, 10M' if without else '100G'} or 1.5GiB)"
	if value is None or value is False:
		return (None, None, None) if without else (None, None, no_size)
	why = None
	if isinstance(value, str):
		text = value.strip()
		if option in ('-L', '-F'):
			text = _PER_SECOND.sub('', text).rstrip()
		if not any(char.isdecimal() for char in text):
			size, why = 0, 'has no number'
		else:
			match = _SIZE_TEXT.fullmatch(text)
			if not match:
				return None, None, no_size
			sign, number, unit = match.groups()
			if number.startswith('.'):
				number = '0' + number   # format_bytes wants a digit before the point
			number = number.rstrip('.')   # and reads 5.G as 5
			if sign == '-' and float(number):
				size, why = 0, 'is below 0'
			else:
				size = format_bytes(number + unit, to_int=True)
				if not size and float(number):
					why = 'is below 1'
	elif isinstance(value, bool) or not isinstance(value, numbers.Real):
		return None, None, no_size
	else:
		try:
			finite = math.isfinite(value)
		except OverflowError:   # an int or a Fraction too large for a float
			finite = True
		if not finite:
			return None, None, no_size
		if value < 0:
			size, why = 0, 'is below 0'
		else:
			size = int(value)
			if not size and value:
				why = 'is below 1'
	if size >= _SIZE_END:
		return None, None, f"{option} {value!r} is too large (a size is below 1000Y)"
	if not without:
		if why == 'has no number':
			return None, None, no_size
		return (size, None, None) if size else (None, None, f"{option} {value!r} is no partition size (it must be above 0)")
	return size, f"Note: {option} {value!r} {why}: {without}" if why else None, None

def _read_sizes(bytes_rate_limit, files_rate_limit, dest_image_size, dd_resize):
	"""((the -L, -F and -dis sizes and the list of -ddr's, each read by _read_size), the notes, what is wrong, a line each).
	-ddr takes a list; a lone size is a list of one."""
	sizes, notes, bad = [], [], []
	def read(option, value):
		size, note, wrong = _read_size(option, value)
		if note:
			notes.append(note)
		if wrong:
			bad.append(wrong)
		return size
	for option, value in (('-L', bytes_rate_limit), ('-F', files_rate_limit), ('-dis', dest_image_size)):
		sizes.append(read(option, value))
	if dd_resize:
		dd_resize = [read('-ddr', size) for size in (dd_resize if isinstance(dd_resize, (list, tuple)) else [dd_resize])]
	return (*sizes, dd_resize), notes, bad

def format_time(seconds):
	"""
	Format the time in seconds to a short, human-readable format.

	Args:
		seconds (int): The time in seconds.

	Returns:
		str: The formatted time in a human-readable format.

	Examples:
		>>> format_time(0)
		'0s'
		>>> format_time(65)
		'1m5s'
		>>> format_time(3661)
		'1h1m1s'
	"""
	try:
		seconds = int(seconds)
	except Exception:
		return seconds
	seconds_in_minute = 60
	seconds_in_hour = 60 * seconds_in_minute
	seconds_in_day = 24 * seconds_in_hour
	seconds_in_month = 30 * seconds_in_day
	seconds_in_year = 365 * seconds_in_day
	years, seconds = divmod(seconds, seconds_in_year)
	months, seconds = divmod(seconds, seconds_in_month)
	days, seconds = divmod(seconds, seconds_in_day)
	hours, seconds = divmod(seconds, seconds_in_hour)
	minutes, seconds = divmod(seconds, seconds_in_minute)
	parts = [
		f"{years:.0f}Y" if years else "",
		f"{months:.0f}M" if months else "",
		f"{days:.0f}D" if days else "",
		f"{hours:.0f}h" if hours else "",
		f"{minutes:.0f}m" if minutes else "",
		f"{seconds:.0f}s" if seconds else "0s",
	]
	return "".join(parts)

#%% -- Hash --
@functools.lru_cache(maxsize=None)
def hash_file(path,size = ...,full_hash=False):
	global xxhash_available
	global HASH_SIZE
	if HASH_SIZE <= 0:
		# Do not hash
		return ''
	if size == ...:
		size = os.path.getsize(path)
	with open(path, 'rb') as f:
		return _hash_stream(f, size, full_hash)

def _hash_stream(f, size, full_hash):
	"""hash_file's hash of f, an open binary file of size bytes: its last HASH_SIZE bytes, or all of it (full_hash)."""
	hasher = xxhash.xxh64() if xxhash_available else hashlib.blake2b()
	if not full_hash:
		# Only hash the last hash_size bytes
		f.seek(-min(HASH_SIZE,size), os.SEEK_END)
	for chunk in iter(lambda: f.read(65536), b''):  # (the default HASH_SIZE: one read, also where f is not buffered)
		hasher.update(chunk)
	return hasher.hexdigest()

def is_file_identical(src_path, dest_path,src_size,full_hash=False,compare_metadata=False,src_st=None,dest_st=None,dest_open=None,src_open=None):
	"""src_st, dest_st: their stats, when the caller has them (copy_file's looks): nothing is stat'ed again. src_open, dest_open:
	callables that open the source, the destination unbuffered (io.FileIO; copy_file's: the file it holds, and relative to the
	directory the door holds), read uncached; without one that side is read by its path, through hash_file's cache."""
	dst_size = dest_st.st_size if dest_st is not None else os.path.getsize(dest_path)
	# try to find the mtime are different
	if src_size != dst_size:
		return False
	src_st, dst_st = src_st or os.stat(src_path), dest_st or os.stat(dest_path)
	# A landing at a time its filesystem could not keep (a source from before 1980, on vfat at or after it) says nothing of its
	# contents: both are read in full, as the move's backstop does, for those files only. Two reads instead of a copy on
	# every rerun; reading on every other time that differs would read a changed file twice before copying it anyway.
	src_ns, dst_ns = src_st.st_mtime_ns, dst_st.st_mtime_ns
	floored = src_ns < _FAT_TIME_FLOOR_NS <= dst_ns
	if not floored and not _mtimes_agree(src_ns, dst_ns):
		return False
	# (Times that only a step could make one are read in full too: once, as such a landing gets its source's time.)
	whole = floored or not _one_time(src_ns, dst_ns, dest_path, dst_st.st_dev)
	# A node has no contents to compare, and opening one is an act of its own (a FIFO waits for a writer): nodes of one kind for
	# the same device are the same, and a changed device number is not.
	if not (stat.S_ISREG(src_st.st_mode) and stat.S_ISREG(dst_st.st_mode)):
		return not floored and stat.S_IFMT(src_st.st_mode) == stat.S_IFMT(dst_st.st_mode) and src_st.st_rdev == dst_st.st_rdev
	if whole:
		if not _same_contents(src_path, dest_path, dest_open, src_open):
			return False
	elif _hash_side(src_path, src_open, src_size, full_hash) != _hash_side(dest_path, dest_open, dst_size, full_hash):
		return False
	if compare_metadata:
		src_st = os.lstat(src_path)
		dst_st = os.lstat(dest_path)
		if (src_st.st_mode, src_st.st_uid, src_st.st_gid) != (dst_st.st_mode, dst_st.st_uid, dst_st.st_gid):
			return False
		src_xattr = _xattr_digest(src_path)
		dst_xattr = _xattr_digest(dest_path)
		if src_xattr is not None and dst_xattr is not None and src_xattr != dst_xattr:
			return False
	return True

def _hash_side(path, opener, size, full_hash):
	"""hash_file's hash of path, or, with an opener, of the file opener() opens: not cached then, as what it opens is not named
	by a path (a key of /proc/self/fd/D/NAME would come back for another file once D is reused)."""
	if opener is None:
		return hash_file(path, size, full_hash)
	if HASH_SIZE <= 0:
		return ''
	with opener() as f:
		return _hash_stream(f, size, full_hash)

class _NameKept(str):
	"""A 'Listing error' in ERRORS of an entry that is in the listing all the same, by its name (get_file_repr)."""

def get_file_repr(filename,append_hash=False,full_hash=False):
	"""filename as a listing holds it; with append_hash as a line of a stored list (-fl): with its hash, or a link's target. One that
	cannot be read is an error and keeps its name, with no hash (as with -hs 0): the list says that it is there."""
	if append_hash:
		try:
			if os.path.islink(filename):
				return f'{filename}:{os.readlink(filename)}'
			return f'{filename}:{hash_file(filename,os.path.getsize(filename),full_hash)}'
		except OSError as e:
			error = _NameKept(f'Listing error: {filename}: {e}')
			eprint(error)
			ERRORS[-1] = error
			return f'{filename}:'
	return filename

#%% -- Path --
def trim_paths(paths, baseDir):
	"""
	Convert a set of absolute paths to relative paths based on a base directory.
	
	Args:
		paths (set or list): A collection of absolute file paths.
		baseDir (str): The base directory to make paths relative to.
	
	Returns:
		set: A set of file paths, each relative to the parent directory of baseDir.
	
	Example:
		>>> sorted(trim_paths({'/home/user/project/file1.py', '/home/user/project/file2.py'}, '/home/user/project/main.py'))
		['file1.py', 'file2.py']
	"""
	return set([os.path.relpath(path,os.path.dirname(baseDir)) for path in paths])

#%% ---- Generate File List ----
_get_file_list_cache = {}

# {a directory as get_file_list was given it: _place_of's answer at its listing}, in the process that lists.
_LISTED_ROOTS = {}

def _place_of(path):
	"""Where a directory about to be listed really lies, links followed as the operator named it: (its path, its (st_dev,
	st_ino)), by one descriptor. None without /proc (_PATH_FDS), or where it cannot be opened: its files are then taken by
	their paths."""
	if not _PATH_FDS:
		return None
	with contextlib.suppress(OSError):
		fd = os.open(path, _HOLD_PATH_FLAGS)
		try:
			st = os.fstat(fd)
			return os.readlink('/proc/self/fd/%d' % fd), (st.st_dev, st.st_ino)
		finally:
			os.close(fd)
	return None

def _as_listed(fd, st, listed):
	"""Whether the source fd holds (copy_file's src_fd, st its fstat) lies in the directory it was listed in. listed: the
	source root's _place_of and the file's path below it. The kernel is asked where the held file lies, so a directory on
	its way that has become a link, or another directory's, is seen whenever it changed. A file renamed within its directory
	is the one listed. Where the two paths differ (a filesystem that folds case may spell a directory another way; a path
	too long to be told), the walk a move's removal takes decides, from the root down and through no link (_parent_below)."""
	root, root_id, below = listed
	with contextlib.suppress(OSError):
		if os.path.dirname(os.readlink('/proc/self/fd/%d' % fd)) == os.path.dirname(os.path.join(root, below)):
			return True
	parent = None
	try:
		parent, name, _ = _parent_below(root, root_id, below)
		return os.path.samestat(os.stat(name, dir_fd=parent, follow_symlinks=False), st)
	except OSError:
		return False
	finally:
		if parent is not None:
			os.close(parent)

def _get_file_list_cache_key(path, exclude, append_hash, full_hash, boundary=None):
	exclude_key = frozenset(exclude) if isinstance(exclude, (list, set)) else exclude
	return (path, exclude_key, append_hash, full_hash, boundary)

def get_file_list(path, exclude=None, append_hash=False, full_hash=False, max_workers=56, drop_cache=False, parallel_file_listing=True, boundary=None):
	"""Unified file list getter with a single cache. Dispatches to get_file_list_serial or get_file_list_parallel based on serial.
	Listing only reads: -rm removes by descriptors (process_remove), not while listing. boundary (-rme's destination
	listing, _filesystem_boundary): stop at another filesystem below the root, and take no sizes."""
	cache_key = _get_file_list_cache_key(path, exclude, append_hash, full_hash, boundary)
	if drop_cache:
		_get_file_list_cache.pop(cache_key, None)
	if cache_key in _get_file_list_cache:
		return _get_file_list_cache[cache_key]
	start_time = time.monotonic()
	# Said for a directory only: a list (-sfl) gives one source per file, two lines each say nothing.
	announce = os.path.isdir(path)
	if announce:
		_LISTED_ROOTS[path] = _place_of(path)
		_end_line()
		print(f"Getting file list for {path}")
	if parallel_file_listing:
		file_list, links, size, folders = get_file_list_parallel(path, max_workers=max_workers, exclude=exclude, append_hash=append_hash, full_hash=full_hash, boundary=boundary)
	else:
		file_list, links, size, folders = get_file_list_serial(path, exclude=exclude, append_hash=append_hash, full_hash=full_hash, boundary=boundary)
	result = (file_list, links, size, folders)
	_get_file_list_cache[cache_key] = result
	if announce:
		# The listing's line ends first (9.73 to 9.95 printed this on its last frame's line).
		_end_line()
		print(f"Time taken to get file list: {time.monotonic() - start_time:0.4f} seconds")
	return result

def _file_list_rate_limit(limiter_state, increment=1):
	"""Throttle file-list iteration based on FILES_RATE_LIMIT."""
	if not limiter_state:
		return
	increment_added = False
	while True:
		if not increment_added:
			limiter_state['count'] += increment
			increment_added = True
		elapsed = time.monotonic() - limiter_state['start_time']
		limit = limiter_state['limit']
		allowed = limit * elapsed
		count = limiter_state['count']
		if count <= allowed:
			return
		wait_for = (count - allowed) / limit
		time.sleep(min(0.1, max(0.01, wait_for)))

def _makedirs(name, mode=0o777, exist_ok=False):
	"""os.makedirs(name, mode, exist_ok) without its recursion (one frame per missing level: a tree deeper than about 1000
	levels raised RecursionError): the missing parents are made from the top (default mode; one made meanwhile is
	fine), then name with mode, unless it ends in '.' (made with them, as in os.makedirs); an existing name is fine only
	with exist_ok when it is a directory."""
	missing = []
	head = os.path.dirname(name.rstrip(os.sep))
	while head and not os.path.exists(head):
		missing.append(head)
		parent = os.path.dirname(head.rstrip(os.sep))
		if parent == head:
			break
		head = parent
	for directory in reversed(missing):
		try:
			os.mkdir(directory)
		except FileExistsError:
			pass
	if missing and os.path.basename(name.rstrip(os.sep)) == os.curdir:
		# xxx/newdir/. exists once xxx/newdir does
		return
	try:
		os.mkdir(name, mode)
	except OSError:
		if not exist_ok or not os.path.isdir(name):
			raise

def _walk(top, device=None, foreign=None, tick=None):
	"""os.walk(top) top-down, symlinks to directories listed but not entered, unreadable directories skipped, without
	recursion (os.walk recursed once per level before Python 3.12). The caller may prune dirnames in place. With
	device (-rme), each directory below top is opened as it is entered (_enter_directory, which refuses a symlink) and
	one then on another device (a filesystem mounted on entering it: an NFSv4 submount, an automount; or, not opened,
	by its lstat) is not walked; foreign, when given, is called with its path. Each is read through its descriptor
	(_scan_target), and a symlink is among the filenames (its d_type: no lstat). tick, when given, is called with the
	directory being listed for each entry it reads (the removal's line: _remove_tree_fd)."""
	enter = device is not None
	pending = [top]
	while pending:
		dirpath = pending.pop()
		dirnames, filenames = [], []
		fd = None
		try:
			if enter:
				# top is the destination (its device is device): opened, not checked.
				if dirpath is top:
					fd = os.open(dirpath, _DIRECTORY_FLAGS)
				else:
					try:
						fd = _enter_directory(dirpath, device)
					except OSError:
						# Not opened (EACCES, EIO, a mount that failed): its device as lstat says, as before 9.77.
						if foreign is not None and _lstat_device(dirpath) not in (None, device):
							foreign(dirpath)
						continue
					if fd is None:
						if foreign is not None:
							foreign(dirpath)
						continue
			target = _scan_target(fd, dirpath) if fd is not None else dirpath
			if target is None:
				continue
			with os.scandir(target) as entries:
				for entry in entries:
					if tick is not None:
						tick(dirpath)
					try:
						is_dir = entry.is_dir(follow_symlinks=not enter)
					except OSError:
						is_dir = False
					(dirnames if is_dir else filenames).append(entry.name)
		except OSError:
			continue
		finally:
			if fd is not None:
				os.close(fd)
		yield dirpath, dirnames, filenames
		for name in reversed(dirnames):
			path = os.path.join(dirpath, name)
			if enter or not os.path.islink(path):
				pending.append(path)

def _rmtree(path, exclude=None, report=False):
	"""shutil.rmtree(path) without recursion (it recursed once per level before Python 3.13), by directory descriptors
	(_remove_tree_fd): a missing path raises FileNotFoundError, and a tree that is not gone raises the first error, with
	the full path as its filename (an ENOTEMPTY one when nothing failed). With report (delete_file_bulk) every error is
	recorded instead ('Remove process exception'). exclude: patterns matched against the paths as path spells them;
	what they match stays, with the directories holding it."""
	path = os.fspath(path)
	# As given ('link/..' is the link target's parent, as for shutil.rmtree; no lexical abspath); '' is nothing.
	absolute = path.rstrip(os.sep) or path
	if not path or not os.path.lexists(absolute):
		raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
	_, _, errors = _remove_tree_fd(absolute, _directory_identity(absolute), exclude, remove_files=True, spelled=path)
	if report:
		for failed, error in errors:
			eprint(f'Remove process exception:\n Deleting {failed} generated an exception: {error}')
		return
	if errors:
		failed, error = errors[0]
		raise type(error)(error.errno, error.strerror, failed) if isinstance(error.errno, int) else error
	if not exclude and os.path.lexists(absolute):
		raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), path)

def _scan_dir(root, label=None):
	"""os.scandir(root)'s entries (root a path or a directory descriptor; label names it). A directory that cannot be
	opened or read on (EACCES, EIO) is recorded as a 'Listing error' and gives the entries read so far, so the rest of
	the tree is still listed."""
	try:
		with os.scandir(root) as entries:
			yield from entries
	except OSError as e:
		eprint(f'Listing error: {label if label is not None else root}: {e}')

# A directory opened to be listed, as given ('link/' is the link's target).
_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_CLOEXEC', 0)

def _lstat_device(path):
	"""path's st_dev as lstat says (a filesystem mounted on entering it not mounted yet: its parent's), or None."""
	try:
		return os.lstat(path).st_dev
	except OSError:
		return None

def _enter_directory(path, device):
	"""A descriptor of directory path opened as a listing enters it, or None when it is then on another device than
	device: a filesystem mounted on entering it (an automount, an NFSv4 submount) has its parent's device and no
	mountinfo entry until it is opened (lstat does not mount it). Raises OSError when it cannot be opened: ELOOP or
	ENOTDIR when it is no longer a directory (_BELOW_FLAGS: a symlink is not followed)."""
	fd = os.open(path, _BELOW_FLAGS)
	try:
		if os.fstat(fd).st_dev == device:
			return fd
	except BaseException:
		os.close(fd)
		raise
	os.close(fd)
	return None

def _named_special(path):
	"""True when path itself (lstat) is a FIFO, socket or device node."""
	try:
		mode = os.lstat(path).st_mode
	except OSError:
		return False
	return stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode) or stat.S_ISBLK(mode) or stat.S_ISCHR(mode)

def _special_file_kind(entry):
	"""'FIFO', 'socket', 'block device' or 'character device' for such a scandir entry, else None: a regular file,
	directory or link, or an entry deleted since the directory was read (without d_type, is_file() stats it, and a
	deleted entry is then neither file nor directory nor link; it is gone, nothing to copy)."""
	try:
		mode = entry.stat(follow_symlinks=False).st_mode
	except FileNotFoundError:
		return None
	for is_kind, kind in ((stat.S_ISFIFO, 'FIFO'), (stat.S_ISSOCK, 'socket'), (stat.S_ISBLK, 'block device'), (stat.S_ISCHR, 'character device')):
		if is_kind(mode):
			return kind
	return None

def _visible_mount_points(entries=None):
	"""The mount points of mountinfo (entries) that path lookup reaches: a mount hidden under a later one is left out."""
	entries = _mountinfo_entries() if entries is None else entries
	hidden = _hidden_mounts(entries)
	return frozenset(entry['mount_point'] for index, entry in enumerate(entries) if index not in hidden)

def _filesystem_boundary(listed_root, real_root, visible=None):
	"""What -rme leaves alone below a destination, as rsync -x: (the visible mount points strictly below real_root,
	spelled as a listing of listed_root names them (the destination as given: 'dst/share' for 'dst/'), real_root's
	device, None on Windows, whose DirEntry.stat reports no device). A listing given it skips those mount points (bind
	mounts, of files too) and the directories on another device (a btrfs subvolume, a mount mountinfo does not show)."""
	visible = _visible_mount_points() if visible is None else visible
	real_prefix = real_root.rstrip(os.sep) + os.sep
	listed_prefix = os.path.join(listed_root, '')
	points = frozenset(listed_prefix + point[len(real_prefix):] for point in visible if point.startswith(real_prefix))
	device = None
	if os.name != 'nt':
		# As opened (mounted, should it be mounted on entering it): what the listing and the walk find there.
		identity = _directory_identity(real_root)
		device = identity[0] if identity else None
	return (points, device)

def get_file_list_serial(root,exclude=None,append_hash=False,full_hash=False,recurse=True,_rate_limiter=None,respect_file_rate_limit=True,boundary=None,known_dir=False,show=True):
	"""(files, links, size, folders) below root. Iterative: a tree deeper than Python's recursion limit (about 1000
	levels) is listed too; each directory below root gets the checks a call for it as root would (length, exclude,
	link, file, directory). recurse False lists root's entries only (its directories in folders, unchecked: a listing of
	each says). boundary: see get_file_list. known_dir: root comes from a parent's listing (-pfl), which said directory:
	checked as a directory below root is. show: draw the listing's line every _LINE_INTERVAL seconds (_show_listing); a
	-pfl job's call does not (the parent's loop draws it): in a pool worker with live counts (_my_live) it puts what it has
	listed so far, its files, its links and its folders (a cell each), in its cells every _LINE_INTERVAL seconds, and the
	rest when it ends, for the parent's line."""
	global FILES_RATE_LIMIT
	if _rate_limiter is None and respect_file_rate_limit and FILES_RATE_LIMIT > 0:
		_rate_limiter = {'start_time': time.monotonic(), 'count': 0, 'limit': FILES_RATE_LIMIT}
	file_list = set()
	links = set()
	folders = set()
	size = 0
	start_time = time.monotonic()
	globalStartTIme = start_time
	live, cell = (None, 0) if show else _my_live()
	published, publish_at = [0, 0, 0], start_time + _LINE_INTERVAL
	def publish():
		# Whole 8-byte stores into this worker's own cells (files, links, folders); what the job has found since its last one goes
		# on top (cumulative: the parent subtracts what the jobs it has taken returned). The root is in folders, as the parent has
		# it already: not counted.
		found = len(file_list), len(links), len(folders) - (root in folders)
		for index in range(3):
			live[cell + index] += found[index] - published[index]
		published[:] = found
	# -rme's destination listing: each directory below the root is opened before anything else (_enter_directory), so a
	# filesystem mounted on entering it (an NFSv4 submount, an automount: its parent's device, and no mountinfo entry,
	# until then) is mounted and its device checked before anything in it is read; another device is another
	# filesystem, left alone. The root is the destination (its device is the boundary's): opened, not checked. Each is
	# read through its descriptor (_scan_target).
	enter = boundary is not None and boundary[1] is not None
	# The patterns that name directories only ('keep/', is_excluded): asked once an entry is known to be one.
	of_directories = frozenset(pattern for pattern in exclude or () if pattern.endswith('/'))
	pending = [root]
	try:
		while pending:
			current = pending.pop()
			# skip if path is longer than 4096 characters: not listed, so not copied (an error: a move must not delete it).
			if len(current) > 4096:
				eprint(f'Listing error: {current}: path longer than 4096 characters, not listed')
				continue
			scan_fd = enter_error = None
			if current is root and not known_dir:
				if exclude and is_excluded(current,exclude):
					continue
				is_link, is_file, is_dir = os.path.islink(current), None, None
			else:
				if enter:
					try:
						scan_fd = _enter_directory(current, boundary[1])
						if scan_fd is None:
							continue
					except OSError as e:
						# No longer a directory (ELOOP, ENOTDIR: the lstat below says what it is), or one that cannot be
						# opened, reported once the lstat says directory.
						enter_error = e
				if scan_fd is not None:
					is_link, is_file, is_dir = False, False, True
				else:
					# Its parent's entry passed exclude and said directory: one lstat sees a swap since (to a link, a file).
					try:
						mode = os.lstat(current).st_mode
					except OSError:
						mode = 0
					is_link, is_file, is_dir = stat.S_ISLNK(mode), stat.S_ISREG(mode), stat.S_ISDIR(mode)
			if is_link:
				_file_list_rate_limit(_rate_limiter)
				links.add(get_file_repr(current,append_hash,full_hash))
				continue
			if is_file or (is_file is None and os.path.isfile(current)):
				_file_list_rate_limit(_rate_limiter)
				size += get_file_size(current)
				file_list.add(get_file_repr(current,append_hash,full_hash))
				continue
			if not (is_dir or (is_dir is None and os.path.isdir(current))):
				# A FIFO, socket or device the operator named is a source (not a socket on macOS: _skipped_socket), copied as cp -a
				# copies it (one met in a tree is skipped by the walk); never hashed: opening it is an act of its own.
				if not (current == root and _named_special(current)):
					eprint(f'Source path type error: {current} is not a file or directory')
				file_list.add(current)
				continue
			folders.add(current)
			if enter and scan_fd is None:
				if enter_error is None:
					try:
						scan_fd = os.open(current, _DIRECTORY_FLAGS)
					except OSError as e:
						enter_error = e
				if enter_error is not None:
					eprint(f'Listing error: {current}: {enter_error}')
					continue
			try:
				target = _scan_target(scan_fd, current) if scan_fd is not None else current
				if target is None:
					eprint(f'Listing error: {current}: it was replaced since it was opened')
					continue
				for entry in _scan_dir(target, current):
					path = os.path.join(current, entry.name) if scan_fd is not None else entry.path
					if show:
						currentTime = time.monotonic()
						if currentTime - start_time > _LINE_INTERVAL:
							start_time = currentTime
							# The seconds since the listing started as the iteration.
							_show_listing(current, int(currentTime - globalStartTIme), len(file_list), len(links), len(folders), size, _rate_limiter)
					elif live is not None and time.monotonic() >= publish_at:
						publish()
						publish_at = time.monotonic() + _LINE_INTERVAL
					if exclude and is_excluded(path,exclude):
						continue
					try:
						# -rme's destination listing: another filesystem below the destination is left alone, unlisted: a
						# mount point by name here (nothing stat'ed), a directory on another device once entered (above).
						if boundary is not None and path in boundary[0]:
							continue
						if entry.is_symlink():
							_file_list_rate_limit(_rate_limiter)
							if boundary is None:
								size += get_file_size(path)
							links.add(get_file_repr(path,append_hash,full_hash))
						elif entry.is_file(follow_symlinks=False):
							_file_list_rate_limit(_rate_limiter)
							if boundary is None:
								size += get_file_size(path)
							file_list.add(get_file_repr(path,append_hash,full_hash))
						elif entry.is_dir(follow_symlinks=False):
							if of_directories and is_excluded(path, of_directories, directory=True):
								continue
							if recurse:
								pending.append(path)
							else:
								folders.add(path)
						else:
							kind = _special_file_kind(entry)
							if kind:
								# Not copied or compared; a move (-rm) leaves it in place (remove_moved_sources).
								eprint(f'Special file skipped: {path} is a {kind}; hpcp does not copy FIFOs, sockets or device nodes')
					except OSError as e:
						# One entry that cannot be read (its hash, a link target) is recorded; the others are still listed.
						eprint(f'Listing error: {path}: {e}')
			finally:
				if scan_fd is not None:
					os.close(scan_fd)
	except BaseException:
		if live is not None:
			# A job that raises returns nothing of what it listed (the parent leaves the folder's entries out): what it put in
			# its cells comes off again, or the line would count it for the rest of the listing.
			for index in range(3):
				live[cell + index] -= published[index]
		raise
	if live is not None:
		publish()
	return frozenset(file_list), frozenset(links) , size, frozenset(folders - set(['.', '..']))

def get_file_list_parallel(path,max_workers=56,exclude=None,append_hash=False,full_hash=False,boundary=None):
	global FILES_RATE_LIMIT
	# skip if path is longer than 4096 characters (an error, as in get_file_list_serial)
	if len(path) > 4096:
		eprint(f'Listing error: {path}: path longer than 4096 characters, not listed')
		return frozenset() ,frozenset(),0,frozenset()
	if exclude and is_excluded(path,exclude):
		return frozenset() ,frozenset(),0,frozenset()
	if os.path.islink(path):
		return frozenset() ,frozenset([get_file_repr(path,append_hash,full_hash)]),0,frozenset()
	if os.path.isfile(path):
		realSize = get_file_size(path)
		return frozenset([get_file_repr(path,append_hash,full_hash)]) ,frozenset(), realSize,frozenset()
	if os.path.isdir(path):
		started = time.monotonic()
		file_list, link_list , size, folder_list = get_file_list_serial(
			path,
			exclude=exclude,
			append_hash=append_hash,
			full_hash=full_hash,
			recurse=False,
			respect_file_rate_limit=False,
			boundary=boundary,
		)
		file_list = set(file_list)
		link_list = set(link_list)
		folder_list = set(folder_list)
		folders_to_expand = deque(folder_list - set([path]))
		enqueued_folders = set(folders_to_expand)
		futures = {}
		listing_start_time = time.monotonic()
		listed_items = len(file_list) + len(link_list)
		# A folder's listing that crashed (this default): its folder stays, as before 9.77.
		no_result = (frozenset(), frozenset(), 0, frozenset())
		# The listing's line, in the serial listing's style, here in the parent (the jobs draw none, so two processes never draw
		# one line): every _LINE_INTERVAL seconds, the folder the oldest running job lists and what the jobs have listed so far:
		# those they returned, and what each running one has put in its worker's live cells (get_file_list_serial: its files,
		# links and folders, each under its own label; 9.96 counted a running job's links under Files). A wide folder counts as it
		# is listed.
		due = listing_start_time + _LINE_INTERVAL
		current = path
		live = _new_live(max_workers)
		# What the jobs taken so far returned: the live cells hold it too (a job's last publish comes before its result).
		taken_files = taken_links = taken_folders = 0
		with _pool(max_workers, rate=(None, 0, 0, live) if live is not None else None) as executor:
			while folders_to_expand or futures:
				now = time.monotonic()
				if now >= due:
					due = now + _LINE_INTERVAL
					# (The cells are read one by one, so a count can be a little behind a result just taken: never below it.) Once
					# the pool is broken (a worker killed outright, which no job's rollback reaches) no running job returns, and the
					# line counts what the jobs returned.
					more_files = more_links = more_folders = 0
					if live is not None and not _POOL_BROKEN:
						more_files = max(0, _live_sum(live) - taken_files)
						more_links = max(0, _live_sum(live, 1) - taken_links)
						more_folders = max(0, _live_sum(live, 2) - taken_folders)
					current = next(iter(futures.values()), current)
					_show_listing(current, int(now - started), len(file_list) + more_files, len(link_list) + more_links,
						len(folder_list) + more_folders, size)
				under_rate_limit = (
					FILES_RATE_LIMIT <= 0
					or listed_items <= FILES_RATE_LIMIT * (time.monotonic() - listing_start_time)
				)
				while folders_to_expand and len(futures) < max_workers and under_rate_limit:
					folder = folders_to_expand.popleft()
					futures[_submit_task(
						executor,
						get_file_list_serial,
						folder,
						exclude=exclude,
						append_hash=append_hash,
						full_hash=full_hash,
						recurse=False,
						respect_file_rate_limit=False,
						boundary=boundary,
						known_dir=True,
						show=False,
					)] = folder
					under_rate_limit = (
						FILES_RATE_LIMIT <= 0
						or listed_items <= FILES_RATE_LIMIT * (time.monotonic() - listing_start_time)
					)
				if not futures:
					if folders_to_expand and FILES_RATE_LIMIT > 0:
						time.sleep(0.05)
					continue
				# Until the next frame is due (one already due waits for nothing: the frame above moves the time on).
				done = _wait(futures, executor, min(1, max(0, due - time.monotonic())))
				for doneTask in done:
					folder_path = futures.pop(doneTask)
					result = _task_result(doneTask, no_result, 'Listing error')
					dir_file_list, dir_link_list, dir_size, dir_folder_list = result
					taken_files += len(dir_file_list)
					taken_links += len(dir_link_list)
					taken_folders += len(dir_folder_list) - (folder_path in dir_folder_list)
					if result is not no_result and folder_path not in dir_folder_list:
						# Its listing did not list it as a directory (another filesystem once entered, -rme; a link or
						# a file since; one too long): not a folder, as in a serial listing.
						folder_list.discard(folder_path)
					file_list.update(dir_file_list)
					link_list.update(dir_link_list)
					size += dir_size
					listed_items += len(dir_file_list) + len(dir_link_list)
					for sub_folder in dir_folder_list:
						if sub_folder != folder_path and sub_folder not in enqueued_folders:
							folders_to_expand.append(sub_folder)
							enqueued_folders.add(sub_folder)
					folder_list.update(dir_folder_list)
			
	else:
		if not _named_special(path):
			eprint(f'Source path type error: {path} is not a file or directory')
		return frozenset([path]) ,frozenset(), 0,frozenset()
	return frozenset(file_list), frozenset(link_list) ,size, frozenset(folder_list - set(['.', '..']))


#%% ---- Delete Files ----
def delete_file_bulk(paths, exclude=None):
	"""Remove paths (a directory with what is in it, as -rm does). Returns (bytes, seconds, how many paths it went through
	without an exception: a directory counts as one even when an excluded entry or a failure inside it stays), the contract of a
	delete_file_list_parallel remover."""
	total_size = 0
	removed = 0
	start_time = time.monotonic()
	for path in paths:
		if exclude and is_excluded(path, exclude):
			continue
		if os.path.lexists(path):
			try:
				total_size += os.lstat(path).st_size
				if os.path.isdir(path) and not os.path.islink(path):
					# By descriptors, without recursion, every failure recorded; excluded entries (matched as path spells
					# them) stay, with the directories holding them.
					_rmtree(path, exclude, report=True)
				else:
					os.remove(path)
				removed += 1
			except Exception as exc:
				eprint(f'Remove process exception:\n Deleting {path} generated an exception: {exc}')
	endTime = time.monotonic()
	return total_size, endTime - start_time, removed

def delete_file_list_parallel(file_list, max_workers, verbose=False,files_per_job=1,init_size=0,remover=None,report=True,collect=None):
	"""Delete file_list in pool jobs; remover (a worker body taking a list of paths, returning (bytes, seconds, how many it
	removed)) is delete_file_bulk unless given. Without report the jobs' error lines and errors are left out (_task_result): the
	caller's next step meets and reports what they could not remove. Returns (paths handled: the "Deleted" bar's count, bytes,
	the sum of what the jobs' removers counted: paths for delete_file_bulk, files and links unlinked for _remove_listed_files; a
	job that died part way counts none, its unlinks left out), and a fourth where the jobs' removers gave one and collect is
	None: their sum, kept out of the bar's size and -L's pace. collect: called in this process with the values a job's remover
	returned past its third, as each such job comes back (process_remove's -rwloff jobs with count_bytes: the bytes and the
	records of _remove_listed_files); a job that died part way gives none. With collect the return is the three values."""
	remover = remover or delete_file_bulk
	freed = None
	global FILES_RATE_LIMIT
	global BYTES_RATE_LIMIT
	total_files = len(file_list)
	file_list_iterator = iter(file_list)
	removed = 0
	start_time = time.monotonic()
	last_refresh_time = start_time
	futures = {}
	if FILES_RATE_LIMIT or BYTES_RATE_LIMIT:
		max_scheduled_jobs = max_workers
	else:
		max_scheduled_jobs = max_workers * 1.2
	files_per_job = max(1,files_per_job)
	apb = Adaptive_Progress_Bar(total_count=total_files,total_size=init_size,last_num_job_for_stats=max(1,max_workers // 2),process_word='Deleted',
							 suppress_all_output=verbose,bytes_rate_limit=BYTES_RATE_LIMIT,files_rate_limit=FILES_RATE_LIMIT)
	last_transition_time = time.monotonic()
	last_under_limit = True
	with _pool(max_workers) as executor:
		while file_list_iterator or futures:
			# counter = 0
			under_limit = apb.under_rate_limit()
			while file_list_iterator and len(futures) < max_scheduled_jobs and under_limit:
				delete_files = []
				try:
					for _ in range(round(files_per_job)):
						delete_files.append(next(file_list_iterator))
					future = _submit_task(executor, remover, delete_files)
					futures[future] = delete_files
					# counter += 1
				except StopIteration:
					if delete_files:
						future = _submit_task(executor, remover, delete_files)
						futures[future] = delete_files
					file_list_iterator = None

			done = _wait(futures, executor)

			current_iteration_total_run_time = 0
			for doneTask in done:
				delete_files = futures.pop(doneTask)
				deleted_files_count_this_run = len(delete_files)
				# (A job that died part way counts as none, its default: what it unlinked before is left out of the count. Its error
				# line and the exit status stand.)
				rmSize, rmTime, rmCount, *counted = _task_result(doneTask, (0, 0, 0), 'Remove process exception', report=report)
				removed += rmCount
				if counted and collect is not None:
					collect(*counted)
				elif counted:
					freed = (freed or 0) + counted[0]
				current_iteration_total_run_time += rmTime
				apb.update(num_files=deleted_files_count_this_run,cpSize=rmSize,cpTime=rmTime,files_per_job=files_per_job)
			apb.scheduled_jobs = len(futures)
			apb.print_progress()
			if done:
				if verbose:
					print(f'\nAverage rmtime is {current_iteration_total_run_time / len(done):0.2f} for {len(done)} jobs with {deleted_files_count_this_run} files each')
				if file_list_iterator and deleted_files_count_this_run == round(files_per_job) and (current_iteration_total_run_time / len(done) > 5 or time.monotonic() - last_refresh_time > 5):
					files_per_job /= MAGIC_NUMBER
					if verbose:
						print(f'\nCompletion time is long, changing files per job to {files_per_job}')
				elif file_list_iterator and deleted_files_count_this_run == round(files_per_job) and current_iteration_total_run_time / len(done) < 1:
					files_per_job *= MAGIC_NUMBER
					if verbose:
						print(f'\nCompletion time is short, changing files per job to {files_per_job}')
				if files_per_job < 1:
					files_per_job = 1
			else:
				max_scheduled_jobs = max(1, max_scheduled_jobs -1)
				if not under_limit:
					if verbose:
						print('\nWe had hit the rate limit and no job is running currently, setting files per job to 1')
					files_per_job = 1
				time.sleep(apb.refresh_interval)
			if under_limit != last_under_limit:
				last_transition_time = time.monotonic()
				last_under_limit = under_limit
			elif time.monotonic() - last_transition_time > 1:
				if under_limit:
					max_scheduled_jobs =  min(max_scheduled_jobs * MAGIC_NUMBER, max_workers * 1.2)
					if verbose:
						print(f'\nUnder rate limit for a while, increasing max scheduled jobs to {max_scheduled_jobs}')
				else:
					max_scheduled_jobs = max(1, max_scheduled_jobs / MAGIC_NUMBER)
					if verbose:
						print(f'\nOver rate limit for a while, decreasing max scheduled jobs to {max_scheduled_jobs}')
			last_refresh_time = time.monotonic()
	endTime = time.monotonic()
	apb.stop()
	_print_operation_summary(apb, endTime - start_time)
	return (apb.item_counter, apb.size_counter, removed) + (() if freed is None else (freed,))

#%% ---- Copy Files ----
def _chown_like_cp(path, st, base=None, **how):
	"""Give path st's owner and group, as cp -a does: without privileges another user's ownership cannot be kept,
	so keep at least the group (one the user belongs to) and treat the rest as no error. So for root where the filesystem keeps no
	such owner (_keeps_owner; base: a directory on it, its descriptor or path); root's other failures raise.
	Returns (owner kept, group kept), as path has them now (it may have had the right owner already). how: os.chown's and
	os.stat's keywords (follow_symlinks=False: a link at the name is changed, never what it leads to)."""
	refused = errno.EPERM, errno.EACCES, errno.EINVAL  # (EINVAL: an id that a container's user namespace does not hold)
	try:
		os.chown(path, st.st_uid, st.st_gid, **how)
		return True, True
	except OSError as e:
		if e.errno not in refused or os.geteuid() == 0 and (base is None or _keeps_owner(base, os.stat(base).st_dev, st.st_uid, st.st_gid)):
			raise
		try:
			os.chown(path, -1, st.st_gid, **how)
		except OSError as group:
			if group.errno not in refused:
				raise
	now = os.stat(path, **how)
	return now.st_uid == st.st_uid, now.st_gid == st.st_gid

#%% -- macOS calls Python's os module lacks: fchflags, the xattr calls, ACLs (libc, through ctypes) --
_LIBC = []

def _libc():
	"""The C library through ctypes on macOS and the BSDs, or None (elsewhere, or no ctypes); loaded on first use."""
	if not _LIBC:
		lib = None
		if sys.platform == 'darwin' or 'bsd' in sys.platform:
			with contextlib.suppress(Exception):
				import ctypes
				if sys.platform == 'darwin':
					lib = ctypes.CDLL(None, use_errno=True)  # libSystem, already loaded: find_library costs about 8 ms a process
				else:
					import ctypes.util
					lib = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)
		_LIBC.append(lib)
	return _LIBC[0]

_LIBC_FUNCTIONS = {}

def _libc_fn(name, argtypes, restype):
	"""libc's name with its C types set, once a process (a skip check calls some for every file); OSError ENOTSUP where libc
	or the call is not there."""
	function = _LIBC_FUNCTIONS.get(name)
	if function is None:
		lib = _libc()
		function = getattr(lib, name, None) if lib is not None else None
		if function is None:
			raise OSError(errno.ENOTSUP, f'{name} is not available here')
		function.argtypes, function.restype = argtypes, restype
		_LIBC_FUNCTIONS[name] = function
	return function

def _libc_error():
	import ctypes
	number = ctypes.get_errno()
	return OSError(number, os.strerror(number))

def _libc_call(name, argtypes, restype, *args):
	"""libc's name(*args), its C types given; raises OSError for its errno where it returns -1 (or NULL for a pointer)."""
	import ctypes
	result = _libc_fn(name, argtypes, restype)(*args)
	if (result is None) if restype is ctypes.c_void_p else (result == -1):
		raise _libc_error()
	return result

def _fchflags(fd, flags):
	"""Set the BSD flags of what fd holds (macOS and the BSDs; Python has no fchflags): never a link put at its name."""
	import ctypes
	_libc_call('fchflags', (ctypes.c_int, ctypes.c_uint), ctypes.c_int, fd, flags)

_XATTR_NOFOLLOW = 0x0001  # <sys/xattr.h>

def _mac_xattr_target(target, follow_symlinks):
	"""(the f-call's prefix and first argument, the options) for target: a descriptor (flistxattr...) or a path, not followed
	where follow_symlinks is False (XATTR_NOFOLLOW)."""
	if isinstance(target, int):
		return 'f', target, 0
	return '', os.fsencode(target), 0 if follow_symlinks else _XATTR_NOFOLLOW

# One read of this many bytes answers a list of names or a value nearly always (com.apple.provenance is 11 bytes, a Finder
# tag list some dozens); a larger one is asked its size and read again.
_MAC_XATTR_BUFFER = 4096

def _mac_read_fn(name):
	"""The read call name (listxattr, flistxattr, getxattr, fgetxattr, acl_get_fd_np, acl_get_link_np, acl_to_text, acl_free)
	bound with its C types (_libc_fn), on its first call in a process; OSError ENOTSUP where libc, or ctypes, is not there (a
	macOS Python without _ctypes: the caller's skip, where 9.96's own import raised ImportError)."""
	if _libc() is None:
		raise OSError(errno.ENOTSUP, f'{name} is not available here')
	import ctypes as c
	path = c.c_int if name[0] == 'f' else c.c_char_p
	if name.endswith('listxattr'):
		types = (path, c.c_char_p, c.c_size_t, c.c_int), c.c_ssize_t
	elif name.endswith('getxattr'):
		types = (path, c.c_char_p, c.c_void_p, c.c_size_t, c.c_uint32, c.c_int), c.c_ssize_t
	elif name == 'acl_get_fd_np':
		types = (c.c_int, c.c_int), c.c_void_p
	elif name == 'acl_get_link_np':
		types = (c.c_char_p, c.c_int), c.c_void_p
	elif name == 'acl_to_text':
		types = (c.c_void_p, c.c_void_p), c.c_void_p
	else:
		types = (c.c_void_p,), c.c_int  # acl_free
	return _libc_fn(name, *types)

_MAC_LOCAL = threading.local()

def _mac_read_buffer():
	"""This thread's buffer of _MAC_XATTR_BUFFER bytes for the read calls, made once (the copy check's threads each have their
	own), and ctypes. Only after a _mac_read_fn, which says ENOTSUP where ctypes is not there."""
	try:
		return _MAC_LOCAL.buffer
	except AttributeError:
		import ctypes
		_MAC_LOCAL.buffer = buffer = (ctypes.create_string_buffer(_MAC_XATTR_BUFFER), ctypes)
		return buffer

# The three read calls (_mac_listxattr, _mac_getxattr, _mac_acl_text) run for every file and directory of a macOS rerun: lean,
# with each call bound once a process, one buffer a thread, and errno read where a call fails. 9.90 to 9.96 imported ctypes,
# built the C types, made a buffer and called helpers on each call: about 7.5 us a file with neither xattrs nor an ACL, where
# the bare calls are about 3.5 (the 9.90 review, macOS 26.6.2).

def _mac_listxattr(target, follow_symlinks=True):
	"""os.listxattr for macOS (libc's listxattr/flistxattr): the names of target's xattrs, as str. One call where they fit
	_MAC_XATTR_BUFFER."""
	if target.__class__ is int:
		function = _LIBC_FUNCTIONS.get('flistxattr') or _mac_read_fn('flistxattr')
		first, options = target, 0
	else:
		function = _LIBC_FUNCTIONS.get('listxattr') or _mac_read_fn('listxattr')
		first, options = os.fsencode(target), 0 if follow_symlinks else _XATTR_NOFOLLOW
	buffer, ctypes = _mac_read_buffer()
	size = _MAC_XATTR_BUFFER
	while True:
		got = function(first, buffer, size, options)
		if got != -1:
			return [os.fsdecode(name) for name in buffer[:got].split(b'\0') if name]
		number = ctypes.get_errno()
		if number != errno.ERANGE:
			raise OSError(number, os.strerror(number))
		size = function(first, None, 0, options)  # larger: its size, then read again (it may grow meanwhile)
		if size == -1:
			number = ctypes.get_errno()
			raise OSError(number, os.strerror(number))
		buffer = ctypes.create_string_buffer(size)

def _mac_getxattr(target, name, follow_symlinks=True):
	"""os.getxattr for macOS: target's xattr name, its whole value (a resource fork too: position 0, its full size). One
	call where it fits _MAC_XATTR_BUFFER."""
	if target.__class__ is int:
		function = _LIBC_FUNCTIONS.get('fgetxattr') or _mac_read_fn('fgetxattr')
		first, options = target, 0
	else:
		function = _LIBC_FUNCTIONS.get('getxattr') or _mac_read_fn('getxattr')
		first, options = os.fsencode(target), 0 if follow_symlinks else _XATTR_NOFOLLOW
	key = os.fsencode(name)
	buffer, ctypes = _mac_read_buffer()
	size = _MAC_XATTR_BUFFER
	while True:
		got = function(first, key, buffer, size, 0, options)
		if got != -1:
			return buffer[:got]
		number = ctypes.get_errno()
		if number != errno.ERANGE:
			raise OSError(number, os.strerror(number))
		size = function(first, key, None, 0, 0, options)  # larger: its size, then read again (it may grow meanwhile)
		if size == -1:
			number = ctypes.get_errno()
			raise OSError(number, os.strerror(number))
		buffer = ctypes.create_string_buffer(size)

_MAC_FORK = 'com.apple.ResourceFork'

def _mac_setxattr(target, name, value, follow_symlinks=True):
	"""os.setxattr for macOS. A resource fork is set whole: the call writes it from position 0 and keeps what lay past the
	value's end (9.90 to 9.97 left a rerun's settle a fork of the source's with the landing's longer tail), so the old one is
	removed first."""
	import ctypes
	prefix, first, options = _mac_xattr_target(target, follow_symlinks)
	if name == _MAC_FORK:
		try:
			_mac_removexattr(target, name, follow_symlinks)
		except OSError as e:
			if e.errno != _ENOATTR:
				raise
	kind = ctypes.c_int if prefix else ctypes.c_char_p
	_libc_call(prefix + 'setxattr', (kind, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int),
		ctypes.c_int, first, os.fsencode(name), value, len(value), 0, options)

def _mac_removexattr(target, name, follow_symlinks=True):
	"""os.removexattr for macOS."""
	import ctypes
	prefix, first, options = _mac_xattr_target(target, follow_symlinks)
	kind = ctypes.c_int if prefix else ctypes.c_char_p
	_libc_call(prefix + 'removexattr', (kind, ctypes.c_char_p, ctypes.c_int), ctypes.c_int, first, os.fsencode(name), options)

# The xattr calls: Python's (Linux), or libc's through ctypes on macOS, which Python's os module lacks there; None elsewhere.
if hasattr(os, 'listxattr'):
	_XATTRS = (os.listxattr, os.getxattr, os.setxattr, os.removexattr)
elif sys.platform == 'darwin':
	_XATTRS = (_mac_listxattr, _mac_getxattr, _mac_setxattr, _mac_removexattr)
else:
	_XATTRS = None

_ACL_TYPE_EXTENDED = 0x00000100  # <sys/acl.h>, macOS's only ACL type

def _mac_acl_text(target):
	"""macOS: target's extended ACL as acl_to_text gives it (a descriptor, or a path not followed), '' for none. Lean, as the
	xattr reads above."""
	if target.__class__ is int:
		acl = (_LIBC_FUNCTIONS.get('acl_get_fd_np') or _mac_read_fn('acl_get_fd_np'))(target, _ACL_TYPE_EXTENDED)
	else:
		acl = (_LIBC_FUNCTIONS.get('acl_get_link_np') or _mac_read_fn('acl_get_link_np'))(os.fsencode(target), _ACL_TYPE_EXTENDED)
	ctypes = _mac_read_buffer()[1]
	if acl is None:
		number = ctypes.get_errno()
		if number == errno.ENOENT:
			return ''  # none: what nearly every file has
		raise OSError(number, os.strerror(number))
	free = _LIBC_FUNCTIONS.get('acl_free') or _mac_read_fn('acl_free')
	try:
		text = (_LIBC_FUNCTIONS.get('acl_to_text') or _mac_read_fn('acl_to_text'))(acl, None)
		if text is None:
			number = ctypes.get_errno()
			raise OSError(number, os.strerror(number))
		try:
			return ctypes.string_at(text).decode('utf-8', 'surrogateescape')
		finally:
			free(text)
	finally:
		free(acl)

def _mac_sync_acl(src, fd):
	"""macOS: give what fd holds src's extended ACL (src a path, not followed, or a descriptor) where its own differs (none: an
	empty one). True when it set one."""
	import ctypes
	wanted = _mac_acl_text(src)
	if _mac_acl_text(fd) == wanted:
		return False
	if wanted:
		acl = _libc_call('acl_from_text', (ctypes.c_char_p,), ctypes.c_void_p, wanted.encode('utf-8', 'surrogateescape'))
	else:
		acl = _libc_call('acl_init', (ctypes.c_int,), ctypes.c_void_p, 0)
	try:
		_libc_call('acl_set_fd_np', (ctypes.c_int, ctypes.c_void_p, ctypes.c_int), ctypes.c_int, fd, acl, _ACL_TYPE_EXTENDED)
	finally:
		_libc_call('acl_free', (ctypes.c_void_p,), ctypes.c_int, acl)
	return True

# -co on macOS: what each xattr name belongs to (_mac_xattr_kind), asked of libc once a process for each name.
_MAC_XATTR_KINDS = {}
_XATTR_INTENT_COPY, _XATTR_INTENT_SAVE = 1, 2  # <xattr_flags.h>: XATTR_OPERATION_INTENT_COPY, XATTR_OPERATION_INTENT_SAVE

def _mac_preserve_fn():
	"""libc's xattr_preserve_for_intent (<xattr_flags.h>, macOS 10.10 on), or None where it is not there."""
	if _libc() is None:
		return None
	import ctypes
	try:
		return _libc_fn('xattr_preserve_for_intent', (ctypes.c_char_p, ctypes.c_uint32), ctypes.c_int)
	except OSError:
		return None

def _mac_co():
	"""Whether this -co run takes macOS's route: cp -X where hpcp holds the file, the names that belong to the content given by
	hpcp (_mac_content_xattrs), the old file's own names and ACL carried to a new file beside (_carry_over). macOS, where
	libc can say which names belong to the content (_mac_preserve_fn); elsewhere cp -f, as 9.97."""
	return CONTENT_ONLY and sys.platform == 'darwin' and _mac_preserve_fn() is not None

def _mac_xattr_kind(name):
	"""-co on macOS: what the xattr name belongs to, by Apple's own rule (<xattr_flags.h>, xattr_preserve_for_intent): 'c' the
	content, which a copy keeps and a safe save does not ("tied to the contents of the file ... re-created when the contents
	of the file change": com.apple.ResourceFork, FinderInfo, quarantine, TextEncoding, root.installed, and a name whose #flags
	hold C), given from the source with the content; 'f' the file, which a safe save keeps (Finder tags and the other
	com.apple.metadata:* names, the system's own marks, any name a program sets), the old file's kept; '' a name neither
	keeps (#N). com.apple.cs.* is content too, beyond Apple's table: codesign keeps there the signature of a file that is no
	Mach-O (a script), and a signature is of the content."""
	kind = _MAC_XATTR_KINDS.get(name)
	if kind is None:
		keep, raw = _mac_preserve_fn(), os.fsencode(name)
		saved = keep(raw, _XATTR_INTENT_SAVE)
		if name.startswith('com.apple.cs.') or (not saved and keep(raw, _XATTR_INTENT_COPY)):
			kind = 'c'
		else:
			kind = 'f' if saved else ''
		_MAC_XATTR_KINDS[name] = kind
	return kind

def _mac_content_xattrs(src_path, fd):
	"""-co on macOS, once cp -X has written the regular file fd holds (in place, a first copy, the new file beside; cp -X
	carries com.apple.quarantine and no other xattr): its names that belong to the content (_mac_xattr_kind 'c') become the
	source's, each of the source's set where fd's differs and each of fd's own the source lacks removed. No other name is
	touched. As Apple's copyfile (cp -f) has it (copyfile_xattr), com.apple.root.installed, which only root may set, is
	skipped where it cannot be set, and a name the system will not let the runner remove (EPERM) stays (copyfile ignores
	every failed removal). macOS lists and reads a file's xattrs only with read permission: a file of the runner's whose
	mode gives its owner none (a 0200 landing, the new file of a 0044 source) has owner read for this step, given through
	fd and taken back; another user's that cannot be listed is given the source's names and keeps its own. Anything else
	that fails raises."""
	try:
		src_names = [name for name in _mac_listxattr(src_path, follow_symlinks=False) if _mac_xattr_kind(name) == 'c']
	except OSError as e:
		if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
			raise
		src_names = []
	mode = None  # fd's mode, where its owner (the runner) has read for this step
	try:
		try:
			names = _mac_listxattr(fd)
		except PermissionError:
			now = os.fstat(fd)
			if now.st_uid != os.geteuid():
				names = None  # another user's file: its names cannot be listed
			else:
				mode = stat.S_IMODE(now.st_mode)
				os.fchmod(fd, mode | stat.S_IRUSR)
				names = _mac_listxattr(fd)
		except OSError as e:
			if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
				raise
			names = []
		for name in names or ():
			if name not in src_names and _mac_xattr_kind(name) == 'c':
				try:
					_mac_removexattr(fd, name)
				except OSError as e:
					if e.errno not in (_ENOATTR, errno.EPERM):
						raise
		for name in src_names:
			try:
				value = _mac_getxattr(src_path, name, follow_symlinks=False)
			except OSError as e:
				if e.errno != _ENOATTR:
					raise
				continue  # gone from the source since its listing
			if names is not None and name in names and _mac_getxattr(fd, name) == value:
				continue
			try:
				_mac_setxattr(fd, name, value)
			except PermissionError:
				if name != 'com.apple.root.installed':
					raise
	finally:
		if mode is not None:
			os.fchmod(fd, mode)

def _mac_open_old(base, name, st):
	"""-co on macOS: the old file of a rewrite beside (st: its look), opened by its name in base (the door's result for its
	directory) for reading, never following a link or waiting on a FIFO (_CARRY_READ_FLAGS): what _co_carry and _carry_over
	read its xattrs and ACL through, never its full path, where a directory on the way swapped for a link would lead them to
	another file. None where it may not be read (macOS reads xattrs only with read permission). FileExistsError where the
	name is gone, a link, or another file than the look's now: _cp_once looks again."""
	try:
		fd = os.open(*_at(base, name), _CARRY_READ_FLAGS, **_fd_of(base))
	except PermissionError:
		return None
	except OSError as e:
		if e.errno in (errno.ENOENT, errno.ELOOP, errno.ENXIO, errno.EOPNOTSUPP):
			raise FileExistsError(errno.EEXIST, 'it changed since it was looked at', name) from None
		raise
	now = os.fstat(fd)
	if (now.st_dev, now.st_ino, stat.S_IFMT(now.st_mode)) != (st.st_dev, st.st_ino, stat.S_IFMT(st.st_mode)):
		os.close(fd)
		raise FileExistsError(errno.EEXIST, 'it changed since it was looked at', name)
	return fd

def _new_file_gid(base):
	"""The group a new file in base (a directory's descriptor or path) takes whoever makes it: the directory's on macOS and the
	BSDs, and on Linux where the directory is set-group-ID; None elsewhere, or where base cannot be asked."""
	try:
		there = os.stat(base)
	except OSError:
		return None
	if sys.platform.startswith('linux'):
		return there.st_gid if there.st_mode & stat.S_ISGID else None
	return there.st_gid if sys.platform == 'darwin' or 'bsd' in sys.platform else None

def _flags_to_set(src_flags, now_flags):
	"""The BSD flags (st_flags) a destination that has now_flags is given for a source's src_flags: all of them in a root run.
	A non-root run sets only the user flags (UF_SETTABLE, the lower 16 bits) and keeps the system flags there, which only
	root can change (SF_*: macOS gives /Users sunlnk), as an owner it cannot keep is no error (_chown_like_cp): chflags with
	a system flag is EPERM for the whole call, a list-mode copy of a path under /Users exited 193 and a move never ended."""
	if os.geteuid() == 0:
		return src_flags
	user = getattr(stat, 'UF_SETTABLE', 0xffff)
	return (now_flags & ~user) | (src_flags & user)

def _named_root(path):
	"""The longest destination the operator named (NAMED_DESTS) that path, absolute, is or lies below; None when there is
	none (no run set them: a library call of copy_file, say)."""
	found = None
	for root in NAMED_DESTS:
		if (path == root or path.startswith(root.rstrip(os.sep) + os.sep)) and (found is None or len(root) > len(found)):
			found = root
	return found

def _landing_of(dest_path, base, landing=None):
	"""(where a copy to dest_path writes, its lstat or None, named). A destination the operator named (-d) is followed when it
	is a link, as cp follows its destination argument (outside a run, every path counts as named); a landing below one is a
	name of the tree and never followed: a link, FIFO, socket or device node there is replaced, never opened (_cp_once).
	base: the door's result for the landing's directory (_dest_directory), which the landing is looked at relative to; None
	where the door found that directory missing: nothing is there. landing: _landing_path(dest_path), where the caller has it."""
	target, named = landing or _landing_path(dest_path)
	if base is None:
		return target, None, named
	try:
		if base.__class__ is int:
			return target, os.lstat(os.path.basename(target), dir_fd=base), named
		return target, os.lstat(os.path.join(base, os.path.basename(target))), named
	except OSError:
		return target, None, named

def _nested_named():
	"""Whether one destination the operator named (NAMED_DESTS) lies inside another, by path: then two landings of one file
	can share a door cursor (_named_root) and copy_file keeps a dup of each answer. Decided once a run in each process (the
	memo is keyed by the NAMED_DESTS object), from the names alone: where a link leads is never read here."""
	if _NESTED_MEMO[0] is not NAMED_DESTS:
		roots = sorted(NAMED_DESTS)
		_NESTED_MEMO[:] = [NAMED_DESTS, any(other != root and other.startswith(root.rstrip(os.sep) + os.sep)
			for root in roots for other in roots)]
	return _NESTED_MEMO[1]

_NESTED_MEMO = [None, False]

def _landing_path(dest_path):
	"""(where a copy to dest_path writes, named), as _landing_of gives them, without its lstat of the landing: below a named
	destination nothing is looked at. A link the operator named leads where one open through it, as cp's goes (the kernel's
	own rules for following it apply), led: the path of what it reached (Linux with /proc). One that leads nowhere, or that the
	kernel refuses, or that leads to what has no path (a pipe, a socket, a removed file: a link to /proc/self/fd/1, say), is
	its own landing, which _judge_landing judges."""
	absolute = os.path.abspath(dest_path)
	root = _named_root(absolute)
	named = root is None or root == absolute
	target = dest_path
	if named and os.path.islink(dest_path):
		if _PATH_FDS:
			with contextlib.suppress(OSError):
				reached = os.open(dest_path, os.O_PATH | getattr(os, 'O_CLOEXEC', 0))
				try:
					path = os.readlink('/proc/self/fd/%d' % reached)
					if os.path.samestat(os.stat(path), os.fstat(reached)):  # (not one unlinked since: "... (deleted)")
						target = path
				finally:
					os.close(reached)
			return target, named
		try:
			os.stat(dest_path)  # through the link, as cp's open goes: the kernel's own rules for following it apply
		except OSError as e:
			if e.errno not in (errno.ENOENT, errno.ELOOP):
				return target, named  # refused (fs.protected_symlinks), or an I/O error: not followed here, _judge_landing keeps it
		target = os.path.realpath(dest_path)
	return target, named

def _kind_of(st):
	"""What st (an lstat) is, in a message."""
	mode = st.st_mode
	for test, kind in ((stat.S_ISLNK, 'link'), (stat.S_ISFIFO, 'FIFO'), (stat.S_ISSOCK, 'socket'), (stat.S_ISBLK, 'block device'),
			(stat.S_ISCHR, 'character device'), (stat.S_ISDIR, 'directory')):
		if test(mode):
			return kind
	return 'file'

def _written_beside(st, named):
	"""True when what st (an lstat, or None) describes is a landing a copy replaces or writes in place (_cp_once): whatever is
	there and is not a directory, except a FIFO or device the operator named (a pipe feed, an image written to a disk), which
	cp writes through. False: cp writes the name."""
	if st is None or stat.S_ISDIR(st.st_mode):
		return False
	return not (named and (stat.S_ISFIFO(st.st_mode) or stat.S_ISCHR(st.st_mode) or stat.S_ISBLK(st.st_mode)))

# What a -co rewrite carries from the old file to the new one besides user.*: the POSIX ACLs and the SELinux label.
# security.capability is not carried: a write in place drops it (the kernel does), so the new content never gets one.
_CO_CARRIED = ('system.posix_acl_access', 'system.posix_acl_default', 'security.selinux')
_XFS_ACL_NAMES = {'trusted.SGI_ACL_FILE': _CO_CARRIED[0], 'trusted.SGI_ACL_DEFAULT': _CO_CARRIED[1]}  # root sees them on EL7

def _co_carry(target, st, base=None):
	"""-co: {name: value} of the xattrs a new file must get for it to stand where target (st: its lstat) is, or None when its
	metadata cannot be carried to a new file (_cp_beside): the runner is not root and does not own it, or its group is
	neither one the runner can give a new file nor the one a new file in base takes by itself (_new_file_gid; base: the
	door's result for its directory, None: not asked), or it holds an xattr hpcp cannot carry (trusted.*, security.ima, a
	filesystem's own; not XFS's own name for an ACL that its system.* name carries), or one whose value cannot be read.
	listxattr failing with ENOTSUP means it has none. On macOS (no os.listxattr) target is the old file's descriptor
	(_mac_open_old), and the names that stay with the file (_mac_xattr_kind 'f') are what is carried (its ACL by
	_carry_over); None for target: it may not be read, so nothing can be said of its names; a path: {}, as on the BSDs (no
	xattr calls)."""
	if os.name != 'posix':
		return None
	euid = os.geteuid()
	if euid != 0 and not (st.st_uid == euid and (st.st_gid == os.getegid() or st.st_gid in os.getgroups()
			or (base is not None and st.st_gid == _new_file_gid(base)))):
		return None
	if not hasattr(os, 'listxattr'):
		if target is None:
			return None
		if not isinstance(target, int):
			return {}
		try:
			names = _mac_listxattr(target)
		except OSError as e:
			return {} if e.errno in (errno.ENOTSUP, errno.EOPNOTSUPP) else None
		carried = {}
		for name in names:
			if _mac_xattr_kind(name) == 'f':
				try:
					carried[name] = _mac_getxattr(target, name)
				except OSError as e:
					if e.errno != _ENOATTR:
						return None
		return carried
	try:
		names = os.listxattr(target, follow_symlinks=False)
	except OSError as e:
		return {} if e.errno in (errno.ENOTSUP, errno.EOPNOTSUPP) else None
	carried = {}
	for name in names:
		if name == 'security.capability' or _XFS_ACL_NAMES.get(name) in names:
			continue
		if not (name.startswith('user.') or name in _CO_CARRIED):
			return None
		try:
			carried[name] = os.getxattr(target, name, follow_symlinks=False)
		except OSError as e:
			if e.errno != errno.ENODATA:
				return None
	return carried

# Whether set-group-ID without group execute is no set-group-ID program, which a write then leaves: Linux's exec and its
# should_remove_suid. macOS's exec honours it (a 2745 program ran with its file's group), and a write by the file's owner
# cleared it (2745 became 0745; macOS 26.6.2, 2026-11-13). Other systems are not measured and get macOS's rule: Linux's is the
# exception (the bit without group execute marked mandatory locking there), and a dropped bit is the safe side.
_SETGID_NEEDS_GROUP_EXECUTE = sys.platform.startswith('linux')

def _write_clears(mode):
	"""The set-ID bits of mode that the kernel clears on a write by a user other than root: set-user-ID, and set-group-ID
	where group execute is set or the platform runs it without (_SETGID_NEEDS_GROUP_EXECUTE)."""
	if mode & stat.S_ISGID and (mode & stat.S_IXGRP or not _SETGID_NEEDS_GROUP_EXECUTE):
		return mode & (stat.S_ISUID | stat.S_ISGID)
	return mode & stat.S_ISUID

def _carry_over(st, temp, carried, held=None, base=None, kind=stat.S_IFREG, old=None):
	"""Give temp, the new file of a -co rewrite, exactly what the old file (st, carried: _co_carry) had: its carried xattrs
	(each set, and any such name temp gained, as an ACL inherited from a default ACL, removed), owner and group (a chown only
	where they differ), and mode, less the set-ID bits a write clears (_write_clears) when the runner is not root, as a write
	in place leaves them. A label the filesystem gives itself (setting security.selinux fails with EOPNOTSUPP: vfat, a
	context= mount) is skipped. Anything else that fails raises. A runner other than root gives the new file owner write while
	it sets the xattrs (a user.* xattr needs it; on macOS owner read too, which listing needs), the exact mode coming last.
	kind: the file type cp made (the source's: a FIFO or device node source is made anew by cp -a).
	old (macOS under -co, a regular new file): the old file's descriptor (_mac_open_old). The names that stay with the file
	(_mac_xattr_kind 'f') are the old file's: each of carried set, and each such name temp gained that the old lacks (cp by
	name copies the source's) removed, but a mark the system put on temp (_MAC_OWN_XATTRS); such a mark of the old file's
	that cannot be set is skipped. The names that belong to the content are the source's (_mac_content_xattrs, or cp by
	name). Then the old file's ACL, exactly (an entry the directory gave temp goes where the old file had none), skipped
	where the filesystem takes none (SMB answers ENOTSUP or EINVAL).
	Every step goes through a descriptor, never temp's name: held, the one hpcp made temp by (_cp_beside); else one opened at
	temp's name without following a link (on Linux with /proc an O_PATH one, reached by its /proc/self/fd name and never
	opened for data, so a node made of a device is not acted on; elsewhere a regular file or a FIFO opened for reading). A
	device node or a socket there (no /proc: an open of one acts on the device, or fails) is reached by its name in base, as
	an identical node is (_settle_identical): chown and the xattr calls never follow a link put at it, chmod where the
	platform can say so (not Linux). What is there must be a file of kind with one name, owned by the runner or already by
	the old file's owner: a link, another type or another user's file put at the name since cp made it (a user who can write
	the directory) is refused, so no chown, chmod or xattr reaches the file a link leads to, and a root run gives no other
	user's file this one's owner and mode. base: the door's result for temp's directory (_cp_beside), which temp's name is
	opened in; None: temp, a path."""
	name = os.path.basename(temp)
	at, at_how = (_at(base, name), _fd_of(base)) if base is not None else ((temp,), {})
	fd = None
	if held is None and (_PATH_FDS or kind in (stat.S_IFREG, stat.S_IFIFO)):
		try:
			fd = os.open(*at, _CARRY_PATH_FLAGS if _PATH_FDS else _CARRY_READ_FLAGS, **at_how)
		except OSError as e:
			if e.errno in (errno.ELOOP, errno.EMLINK):  # a link at the name: O_NOFOLLOW (EMLINK: FreeBSD's word for it)
				raise OSError(errno.EEXIST, 'it was replaced since cp made it', temp) from None
			raise
	try:
		if held is not None:
			now = os.fstat(held)
			xpath = cpath = mpath = held
			xhow, chow, mhow = {}, {}, {}
		else:
			now = os.fstat(fd) if fd is not None else os.lstat(*at, **at_how)
			if stat.S_IFMT(now.st_mode) != kind or now.st_nlink != 1 or now.st_uid not in (os.geteuid(), st.st_uid):
				raise OSError(errno.EEXIST, 'it was replaced since cp made it', temp)
			if fd is not None:
				xpath = cpath = mpath = '/proc/self/fd/%d' % fd if _PATH_FDS else fd  # the first leads to the descriptor's file, and no further
				xhow, chow, mhow = {}, {}, {}
			else:
				xpath, xhow = _io(base, name, temp) if base is not None else temp, {'follow_symlinks': False}
				cpath, chow = at[0], dict(at_how, follow_symlinks=False)
				mpath, mhow = at[0], dict(at_how, **({'follow_symlinks': False} if os.chmod in os.supports_follow_symlinks else {}))
		mac = old is not None and kind == stat.S_IFREG and xpath.__class__ is int
		need = stat.S_IWUSR | (stat.S_IRUSR if mac else 0)
		if (mac or hasattr(os, 'listxattr')) and os.geteuid() != 0 and now.st_mode & need != need:
			# A user.* xattr is set or removed only with write permission, through a descriptor too: the new file of a
			# source without owner write (0444) has it until its exact mode is set below (9.94 to 9.96 kept the old copy: 190).
			# macOS lists and reads a file's xattrs only with read permission (the new file of a 0044 source).
			os.chmod(mpath, stat.S_IMODE(now.st_mode) | need, **mhow)
		if mac:
			try:
				gained = _mac_listxattr(xpath)
			except OSError as e:
				if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
					raise
				gained = []
			for xname in gained:
				if xname not in carried and xname not in _MAC_OWN_XATTRS and _mac_xattr_kind(xname) == 'f':
					_mac_removexattr(xpath, xname)
			for xname, value in carried.items():
				try:
					if xname not in gained or _mac_getxattr(xpath, xname) != value:
						_mac_setxattr(xpath, xname, value)
				except OSError:
					if xname not in _MAC_OWN_XATTRS:
						raise
			try:
				_mac_sync_acl(old, xpath)
			except OSError as e:
				if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
					raise
		elif hasattr(os, 'listxattr'):
			try:
				gained = os.listxattr(xpath, **xhow)
			except OSError as e:
				if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
					raise
				gained = []
			for xname in gained:
				if xname not in carried and (xname.startswith('user.') or xname in _CO_CARRIED[:2]):
					os.removexattr(xpath, xname, **xhow)
			for xname, value in carried.items():
				try:
					os.setxattr(xpath, xname, value, **xhow)
				except OSError as e:
					if not (xname == 'security.selinux' and e.errno in (errno.ENOTSUP, errno.EOPNOTSUPP)):
						raise
		if (now.st_uid, now.st_gid) != (st.st_uid, st.st_gid):
			os.chown(cpath, st.st_uid, st.st_gid, **chow)
		mode = stat.S_IMODE(st.st_mode)
		if os.geteuid() != 0:
			mode &= ~_write_clears(mode)
		os.chmod(mpath, mode, **mhow)
	finally:
		if fd is not None:
			os.close(fd)

# Linux: a file reached through an O_PATH descriptor's /proc/self/fd/N name, never through a link at its own name.
_PATH_FDS = hasattr(os, 'O_PATH') and os.path.isdir('/proc/self/fd')
# How _carry_over opens a new file that cp made by name, never following a link at it: O_PATH on Linux with /proc (it acts on
# nothing it opens); elsewhere (Linux without /proc, macOS, the BSDs) for reading, which fchown, fchmod and the xattr calls
# take, O_NONBLOCK so a FIFO put there is not waited on, O_NOCTTY so a terminal is not taken.
_CARRY_PATH_FLAGS = getattr(os, 'O_PATH', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)
_CARRY_READ_FLAGS = (os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOCTTY', 0) | getattr(os, 'O_NOFOLLOW', 0)
	| getattr(os, 'O_CLOEXEC', 0))

class _Refused(Exception):
	"""A landing this run will not write, for each file it would hold: a 'Destination clash' (213) naming what is there and
	the fix. text(file) is the message for one file. said: this process has printed it (a pinned destination that leads
	elsewhere, _dest_directory): recorded for each file, printed once (_say_refused). note: what a process says once where
	another destination takes the file (_copy_file), or None where nothing is said then. key: what the note is said once a
	process for (_NOTED), where the door keeps no record of the refusal to mark it said (-ncd's, by directory); None: said
	marks it."""
	def __init__(self, before, after, said=False, note=None, key=None):
		super().__init__(before + '...' + after)
		self.before, self.after, self.said, self.note, self.key = before, after, said, note, key
	def text(self, path):
		return f'Destination clash: {self.before}{path}{self.after}'

def _pin_refused(root):
	"""The refusal of a named destination root that no longer leads to the directory this run pinned at its start (NAMED_IDS)."""
	return _Refused(f'{root} now leads to another directory than the one this run started writing in: not copying ',
		'; run hpcp again to write where it leads now',
		note=f'{root} now leads to another directory than the one this run started writing in; nothing is written below it. Run '
			'hpcp again to write where it leads now')

def _say_refused(refusal, what):
	"""refusal's 213 line for what (eprint), or only its record where this process printed it already (refusal.said). A
	refusal with a key is said for this process: no file's note repeats it (_NOTED)."""
	if refusal.key is not None:
		_NOTED.add(refusal.key)
	if refusal.said:
		ERRORS.append(refusal.text(what))
	else:
		eprint(refusal.text(what))

class _KeptOld(Exception):
	"""A copy that left what is at its landing as it was (a rewrite beside whose new copy could not be made, filled, written to
	disk or renamed over it; -rbw's source failing on read; a named link that leads nowhere): 'leaving DEST as it is', 190."""

class _WrittenThrough(Exception):
	"""A copy into a FIFO or device the operator named that failed (cp's message): its reader, or the device, may have a part
	already, so the file is not tried there again (a FIFO whose reader left would hold the run until another came)."""

def _why(e):
	"""What failed, in a few words: an OSError's strerror, or what cp said (multiCMD's error ends with its last lines)."""
	if isinstance(e, OSError) and e.strerror:
		return e.strerror
	text = str(e)
	return text[text.rfind(': cp: ') + 2:] if ': cp: ' in text else text

# The directories the door holds (_dest_directory). Linux with /proc (_PATH_FDS): O_PATH, which search permission on the way is
# enough for, as for a path walk; a call with no dir_fd form reaches a held directory through its /proc/self/fd entry (_io).
# Elsewhere (macOS; Linux without /proc, where an O_PATH descriptor takes no fchmod, fchown, futimens, fsync or flistxattr):
# read, and O_NONBLOCK so a FIFO at the name is never waited on. The named destination is opened following a link (the
# operator named it); each step below it adds O_NOFOLLOW (_door_step).
_HOLD_PATH_FLAGS = getattr(os, 'O_PATH', 0) | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_CLOEXEC', 0)
_HOLD_READ_FLAGS = os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_CLOEXEC', 0)
_O_NOFOLLOW = getattr(os, 'O_NOFOLLOW', 0)

# Per process, in a run (RUN_ID): {named destination (absolute): the directories the door holds from it down to the last
# one asked for (_HeldDirs), or the refusal of one that no longer leads to its pin (NAMED_IDS)}. A forked worker inherits
# its parent's, whose descriptors stay valid in it. The door lends its answer, the cursor's own descriptor: its next call
# below the same named destination may close it, and a number reused then would lead a stale holder's write elsewhere, so
# a caller that holds an answer across another door call keeps a dup of it (_kept) and closes that.
_CURSORS = {}
# The keys of the refusals this process has said (_Refused.key): a directory sync's 213 line, or a file's note (_copy_file).
# Cleared with the cursors.
_NOTED = set()
# [the run whose cursors these are (RUN_ID), this process's budget for them (_hold_budget, taken at the run's start: a forked
# worker inherits it with the limit it was taken from)]
_CURSORS_RUN = [None, None]
# The way by path (9.87's door), where nothing is held (no descriptor calls: Windows; the open-files limit; a directory the read
# route cannot enter): the components this process has walked in the run, each looked at once, and the named destinations
# whose pin it has checked. Cleared with the cursors.
_BY_PATH = {}
# How many directories the door may hold at once in a process: half its open-files limit, so the other half stays for what a
# copy opens beside them (its held file, cp's pipes, the pool's, the skip check's reads). Deeper levels go by path (Linux,
# where hpcp raises the soft limit to the hard one at import, past 262,144, or 2,048 on EL7, deeper than the 4,096 characters a
# listed path holds; macOS 26 takes that raise to unlimited, which has no budget, and where macOS refuses it the soft limit is
# raised to 10240: past 5,120 levels). Taken once a run in each process (_cursors_of_run).

def _hold_budget():
	"""How many directories the door may hold in this process: half the soft open-files limit (None where it is unlimited or
	cannot be read)."""
	with contextlib.suppress(ImportError, ValueError, OSError):
		import resource
		soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
		if soft != resource.RLIM_INFINITY and soft > 0:
			return soft // 2
	return None

def _close_cursors():
	"""Close every descriptor the door holds in this process, and forget what it walked by path (a new run, the run's end)."""
	_BY_PATH.clear()
	_NOTED.clear()
	while _CURSORS:
		held = _CURSORS.popitem()[1]
		if isinstance(held, _HeldDirs):
			held.close_all()

def _cursors_of_run():
	"""What the door holds and remembers is one run's (RUN_ID): a process that meets another run's first closes it."""
	if _CURSORS_RUN[0] != RUN_ID:
		_close_cursors()
		_CURSORS_RUN[:] = [RUN_ID, _hold_budget()]

def _kept(base):
	"""A door's answer (_dest_directory) that its caller holds across another door call: a dup of it where it is a
	descriptor (the caller's to close, _close_base, always in a finally), else itself."""
	return os.dup(base) if base.__class__ is int else base

def _close_base(base):
	"""Close a door's answer kept by its caller (_kept) where it is a descriptor; never one the door lent."""
	if isinstance(base, int):
		os.close(base)

def _close_bases(bases):
	"""Close every kept door answer in bases ({destination: _kept's result}), each even when another's close raises; the first
	error is raised after the last close."""
	error = None
	for base in bases.values():
		try:
			_close_base(base)
		except OSError as e:
			error = error or e
	if error is not None:
		raise error

def _io(base, name, path):
	"""A path for a call that takes no dir_fd (xattrs, an ioctl's open, chflags, cp's argument) on name in base, the door's
	result for path's directory: on Linux with /proc name below base's /proc/self/fd entry, which leads to the directory the
	door holds (only name is looked up there); else path, the logical one (macOS; Linux without /proc)."""
	return '/proc/self/fd/%d/%s' % (base, name) if isinstance(base, int) and _PATH_FDS else path

def _source_io(src):
	"""(what a call that reads a source takes for it, its keywords), src being its path, never followed, or the descriptor
	copy_file holds it by (Linux with /proc: opened O_PATH): its /proc/self/fd entry, which leads to that file, whatever is at
	the path by now."""
	return ('/proc/self/fd/%d' % src, {}) if src.__class__ is int else (src, {'follow_symlinks': False})

def _cp_source(command, src_path, src_fd):
	"""(cp's command with its source, the descriptors it inherits for it). A regular source copy_file holds (src_fd), where cp
	opens a descriptor it inherits by its /proc/self/fd entry (_held_route): that one, followed (-L), so the file the copy was
	decided on is the file it copies. Else its path, which cp -f does not follow either (-P; macOS's cp knows -P only with
	-R)."""
	flags, rest = command[1], command[2:]
	if src_fd is not None and _held_route():
		return [command[0], flags + 'L' if flags.startswith('-a') else flags] + rest + [_HELD_NAME % src_fd], (src_fd,)
	return [command[0], flags + 'P' if flags == '-f' and sys.platform != 'darwin' else flags] + rest + [src_path], ()

def _cp_io(base, name, path):
	"""cp's argument for name in base, the door's result for path's directory: below base's /proc/self/fd entry (_io) where cp
	writes a held file (_held_route: it opens its own /proc/self/fd/N), else path. A cp the probe did not prove able to open
	its own /proc/self/fd (a cp other than GNU cp, an LSM rule, a /proc that does not show it) gets path, as in 9.87."""
	return _io(base, name, path) if _held_route() else path

def _io_fds(base, given, path):
	"""The descriptors a child given given (_cp_io) for path inherits (pass_fds): base's, which /proc/self/fd/BASE names in it."""
	return (base,) if given != path and isinstance(base, int) else ()

def _shown(e, directory, base):
	"""e, an OSError of a call made relative to base (a directory's descriptor) on a name in directory, naming its file(s) by
	the logical path: a bare name joined to directory, a /proc/self/fd/BASE/ prefix (_io) replaced by it. Returns e."""
	if isinstance(base, int):
		prefix = '/proc/self/fd/%d/' % base
		for attribute in ('filename', 'filename2'):
			name = getattr(e, attribute, None)
			if isinstance(name, str):
				if name.startswith(prefix):
					setattr(e, attribute, os.path.join(directory, name[len(prefix):]))
				elif name and os.sep not in name:
					setattr(e, attribute, os.path.join(directory, name))
	return e

def _cp_failed(e, given, target, src_path=None, src_fds=()):
	"""Raise e, cp's failure on target, naming target where cp was given another name for it (given: the held file's
	/proc/self/fd/N or /dev/fd/N; the landing below its held directory, /proc/self/fd/D/NAME), and src_path where it was given
	the source by its descriptor (src_fds: _cp_source's), in the error the runner recorded (ERRORS[-1]) and in the one raised;
	a stop (no Exception) as it is."""
	pairs = [(re.compile(re.escape(_HELD_NAME % fd) + '(?![0-9])'), src_path) for fd in src_fds]
	if given != target:
		pairs.append((re.compile(re.escape(given) + '(?![0-9])'), target))
		name = os.path.basename(target)
		if given.endswith(os.sep + name) and given.startswith('/proc/self/fd/'):
			pairs.append((re.compile(re.escape(given[:-len(name)])), os.path.dirname(target) + os.sep))
	if not pairs:
		raise e
	def mapped(text):
		for pattern, replacement in pairs:
			text = pattern.sub(lambda match: replacement, text)
		return text
	if ERRORS and any(pattern.search(ERRORS[-1]) for pattern, _ in pairs):
		ERRORS[-1] = mapped(ERRORS[-1])  # cp's return-code error, as the runner recorded it
	if not isinstance(e, Exception):
		raise e
	raise RuntimeError(mapped(str(e))) from e

def _by_path_error(e):
	"""Whether the door finishes by path from where e (an OSError of an open) met it: the open-files limit anywhere, and a
	directory the runner may not read where the door holds read descriptors (macOS; Linux without /proc), as 9.87 did. On
	Linux with /proc an O_PATH open needs only search, so EACCES there is the error a path walk meets."""
	return e.errno in (errno.EMFILE, errno.ENFILE) or (e.errno == errno.EACCES and not _PATH_FDS)

def _named_ids(roots):
	"""{root: (st_dev, st_ino)} for each of roots (absolute) that is a directory now, as named (a link followed): the run's pin
	(NAMED_IDS). Opened as the door opens it, once a run: a stat does not mount an automount (an NFSv4 submount) and an
	open does, so a pin taken by stat named the directory below the mount and refused the run's own destination (213). The
	descriptor stays open for the run, as its cursor's root (_dest_directory): an automount or NFS submount that expired
	during a long listing would come back with another device number, and every file would be refused; held, the mount is
	busy, and the workers that open the destination by name (forkserver, spawn) find the same one."""
	_cursors_of_run()
	ids = {}
	for root in roots:
		with contextlib.suppress(OSError):
			if not _DIR_FD_WALK:
				st = os.stat(root)  # the door compares a stat there too (no descriptor walk: Windows)
				if stat.S_ISDIR(st.st_mode):
					ids[root] = (st.st_dev, st.st_ino)
				continue
			fd = os.open(root, _HOLD_PATH_FLAGS if _PATH_FDS else _HOLD_READ_FLAGS)
			kept = False
			try:
				st = os.fstat(fd)
				if stat.S_ISDIR(st.st_mode):
					ids[root] = (st.st_dev, st.st_ino)
					kept = True  # before the cursor takes it: a stop between the two leaks a descriptor, never closes one twice
					_CURSORS[root] = _HeldDirs(fd)
			finally:
				if not kept:
					os.close(fd)
	return ids

def _door_step(base, name, current, make, source, below, first=None):
	"""One component of the way to a landing: name in base (a held directory's descriptor, or its path: _at), current its
	path (messages), below how many components lie below it (the Note's source). Returns name's descriptor (base a
	descriptor; the caller holds it) or current (base a path) once it is a directory; None when it is missing and make is
	False. 9.87's rules, relative to base: a missing one is made (mkdir meeting EEXIST where lstat then finds nothing, on a
	second attempt: vfat iocharset=utf8, ENOENT); a link, FIFO, socket or device node is a name of the tree, unlinked and
	made a directory (a note for a link; _Refused under -ncd, which makes no directory in place of anything, and where its
	directory refuses the unlink); a regular file raises NotADirectoryError, the clash it always was. Three attempts at it,
	the race's bound since 9.85 (workers racing on one path: an unlink meeting ENOENT or EISDIR, a mkdir meeting EEXIST, are
	fine when the next look says directory), and a descriptor's last open after them. An open meeting a link (O_NOFOLLOW) or
	another kind of entry says ENOTDIR (Linux) or ELOOP (macOS): it is looked at by lstat. first: the error of the caller's own
	open of name in base, taken as this first attempt's (a directory made here costs no second failed lookup: on NFS mounted
	actimeo=0 it cost about two GETATTRs)."""
	held = isinstance(base, int)
	how = _fd_of(base)
	widened = set()  # what the runner's own mode was widened for here, once each (_owner_search, _owner_read)
	for attempt in range(4):
		missing = False
		if held:
			try:
				if first is not None:
					error, first = first, None
					raise error
				return os.open(name, (_HOLD_PATH_FLAGS if _PATH_FDS else _HOLD_READ_FLAGS) | _O_NOFOLLOW, dir_fd=base)
			except OSError as e:
				if e.errno == errno.EACCES:
					if 'search' not in widened and (_owner_search(base) or _owner_has_search(base)):
						widened.add('search')
						continue  # base was the runner's own, shut to its owner (0607), and is open to it, by this call or by another
						# worker's between the open and now (the pool's order): open again
					if not _PATH_FDS and 'read' not in widened and _owner_read(base, name):
						widened.add('read')
						continue  # name was, and the read route opens it to read (0207, 0007, 0047): open again
				if e.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
					raise
				missing = e.errno == errno.ENOENT
		if attempt == 3:
			break
		st = None
		if not missing:
			try:
				st = os.lstat(*_at(base, name), **how)
			except FileNotFoundError:
				pass
			else:
				if stat.S_ISDIR(st.st_mode):
					if held:
						continue  # a directory since the open: open it again
					return current
		if st is None:
			if not make:
				return None
			try:
				os.mkdir(*_at(base, name), **how)
			except FileExistsError:
				# Another worker may have made it since the look: look again before calling it vfat's.
				try:
					again = os.lstat(*_at(base, name), **how)
				except FileNotFoundError:
					again = None
				if again is not None and stat.S_ISDIR(again.st_mode):
					if held:
						continue
					return current
				if again is None and attempt:
					raise OSError(errno.ENOENT, 'the directory holds this name in another case and does not find it in this '
						'one (vfat mounted iocharset=utf8: mount with utf8 instead)', current)
				continue
			if held:
				continue
			return current
		if stat.S_ISREG(st.st_mode):
			raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), current)
		kind = _kind_of(st)
		link = os.readlink(*_at(base, name), **how) if stat.S_ISLNK(st.st_mode) else None
		above = source
		for _ in range(below):
			above = above and os.path.dirname(above.rstrip(os.sep))
		named_form = f'name it with -d {_shell_word(current + os.sep)} to write through it' if link is not None else f'remove {current}'
		if NO_CREATE_DIR:
			what = f'{current} is a {kind}' + (f' to {link}' if link is not None else '') + ' and -ncd makes no directory in its place'
			# A directory sync says this refusal as its 213 line; under -nds none runs, so a file's note does, once a process for
			# each directory (the key), and a run without -nds says nothing here (9.93's silence where another destination takes
			# the file, and no directory sync reached its directory: a list run).
			raise _Refused(f'{what}: not copying ', f' below it; {named_form}', key=('-ncd', current) if NO_DIRECTORY_SYNC else None,
				note=f'{what}; nothing is written below it ({named_form})' if NO_DIRECTORY_SYNC else None)
		try:
			os.unlink(*_at(base, name), **how)
		except (FileNotFoundError, IsADirectoryError):
			continue
		except OSError as e:
			parent = os.path.dirname(current)
			raise _Refused(f'cannot replace the {kind} {current}' + (f' (to {link})' if link is not None else '') +
				f' by a directory ({parent}: {e.strerror}): not copying ', f' below it; make {parent} writable, or remove {current}')
		try:
			os.mkdir(*_at(base, name), **how)
		except FileExistsError:
			continue
		if link is not None:
			_line(f'Note: {current} was a link to {link} and is now a directory; nothing was written to {link}. To write through '
				f'a link, name it as the destination: hpcp {_shell_word(above.rstrip(os.sep) + os.sep) if above else "SRC/"} -d '
				f'{_shell_word(current + os.sep)}\n', sys.stdout)
		if not held:
			return current
	raise OSError(errno.EAGAIN, 'it kept changing while it was made a directory', current)

def _owner_search(fd):
	"""Give the directory fd holds owner read, write and search where it is the runner's own (not root) and lacks owner
	search: a mode that shuts its owner out (0607), which a non-root copy or move gives a directory at its end, met by a
	rerun's walk below it before that directory's own start opened it again (_start_directory gives the same). The mode stays
	wider (0707) where no finish sets the directory's exact mode again: under -nds and -co, and in a destination named with -d
	that no source directory lands on. True when it did."""
	if not hasattr(os, 'geteuid') or os.geteuid() == 0:
		return False
	try:
		st = os.fstat(fd)
		if st.st_uid != os.geteuid() or st.st_mode & stat.S_IXUSR or not stat.S_ISDIR(st.st_mode):
			return False
		mode = stat.S_IMODE(st.st_mode) | stat.S_IRWXU
		if _PATH_FDS:
			os.chmod('/proc/self/fd/%d' % fd, mode)  # an O_PATH descriptor takes no fchmod
		else:
			os.fchmod(fd, mode)
	except OSError:
		return False
	return True

def _owner_has_search(fd):
	"""True when the directory fd holds is the runner's own (not root) and its owner can search it: what _owner_search finds
	where another worker gave it owner search between the open that met EACCES and the call, so the open is tried again."""
	if not hasattr(os, 'geteuid') or os.geteuid() == 0:
		return False
	try:
		st = os.fstat(fd)
	except OSError:
		return False
	return st.st_uid == os.geteuid() and stat.S_ISDIR(st.st_mode) and bool(st.st_mode & stat.S_IXUSR)

def _owner_read(base, name):
	"""Give the directory name in base (a held descriptor, or a directory's path) owner read, write and search where it is the
	runner's own (not root) and lacks owner read and search both: the read route (macOS, Linux without /proc) holds a directory
	by a read descriptor, which a mode like 0207, 0007 or 0047 (what the finish of a non-root copy or move can give one)
	refuses its owner, and the walk by path that goes on from there needs search, so _owner_search never reaches it and the
	copy fails. A mode with search (0311, a directory the runner may write and search but not read) is walked by path and left
	as it is. By name relative to base, without following a link (lchmod: macOS's; Linux without /proc has none, and nothing
	changes there). The finish sets the exact mode again where it sets one (not under -nds or -co, nor in a destination named
	with -d that no source directory lands on: the directory keeps owner rwx).

	The name is given owner rwx alone first, and the group and other bits it had are put back through a descriptor opened
	without following a link and checked to be what was looked at: a hard link to another file of the runner's own put at the
	name meanwhile (macOS has no protected_hardlinks) gets 0700, the owner's, never the directory's group and other bits. True
	when it did."""
	if not hasattr(os, 'geteuid') or os.geteuid() == 0:
		return False
	at, how = _at(base, name), _fd_of(base)
	try:
		st = os.lstat(*at, **how)
		if st.st_uid != os.geteuid() or st.st_mode & (stat.S_IRUSR | stat.S_IXUSR) or not stat.S_ISDIR(st.st_mode):
			return False
		os.chmod(*at, stat.S_IRWXU, follow_symlinks=False, **how)
		fd = os.open(*at, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0), **how)
		try:
			now = os.fstat(fd)
			if (now.st_dev, now.st_ino) != (st.st_dev, st.st_ino):
				return False  # another file's name by now: it keeps the owner's 0700, nothing more
			os.fchmod(fd, stat.S_IMODE(st.st_mode) | stat.S_IRWXU)
		finally:
			os.close(fd)
	except (OSError, NotImplementedError, ValueError):  # (Python 3.6 on Linux: ValueError where it cannot do both)
		return False
	return True

def _owner_search_of(base, path):
	"""_owner_search of the directory at path, which base (a descriptor of it, or path itself) holds: through the descriptor
	where there is one, else one opened to read it (a mode with no owner read leaves none: False)."""
	if isinstance(base, int):
		return _owner_search(base)
	try:
		fd = os.open(path, _DIRECTORY_FLAGS)
	except OSError:
		return False
	try:
		return _owner_search(fd)
	finally:
		os.close(fd)

def _door_by_path(start, parts, make, source):
	"""The door's walk by path (9.87's) from start, a directory, through parts: the last path, or None when one is missing and
	make is False. Where no descriptor can be had (_DIR_FD_WALK, _by_path_error)."""
	current = start
	for index, part in enumerate(parts):
		current = os.path.join(current, part)
		if current in _BY_PATH:
			continue  # looked at in this run: 9.87's per-process memo (_BY_PATH), so the walk costs its lstats once
		if _door_step(os.path.dirname(current), part, current, make, source, len(parts) - 1 - index) is None:
			return None
		_BY_PATH[current] = True
	return current

def _dest_directory(path, make=True, source=None, source_file=None):
	"""The one door for a directory below a destination: path as a real directory, and where its names are made from: a
	descriptor of it, lent (the cursor's own: valid until the door's next call in this process below the same named
	destination, never closed by the caller; one that holds it across another door call keeps a dup, _kept), or path
	itself where nothing is held (no named destination above it: a library call; no descriptor calls, _DIR_FD_WALK;
	_by_path_error); None when path or a directory on its way is missing and make is False (not under -ncd for a file's
	parent). The destination the operator named and what is above it are made as os.makedirs makes them, through links (it
	is named), and it is opened once per process in a run, following a link, and checked against the run's pin (NAMED_IDS;
	the parent's open is the pin's, _named_ids): one that leads to another directory now is refused for everything below it
	(_Refused, said once a process).
	Below it each component is opened one level at a time without following a link (_door_step: its rules for
	what is there; source: the source directory that lands at path, to name the -d form in a note, or source_file: a source
	file that lands in path, whose directory that is, worked out only when the door walks), and the levels shared
	with the last path asked for are kept open (_HeldDirs): a directory swapped for a link after it was opened is no longer
	on the way, as hpcp writes into the one it holds, wherever it is now. Where nothing can be held the walk is 9.87's, by path,
	each component looked at once a process in a run (_BY_PATH)."""
	path = os.path.abspath(path)
	root = _named_root(path)
	if root is None:
		if make:
			_makedirs(path, exist_ok=True)
			return path
		return path if os.path.isdir(path) else None
	if _CURSORS_RUN[0] != RUN_ID:
		_cursors_of_run()
	parts = path[len(root.rstrip(os.sep)) + 1:].split(os.sep) if path != root else []
	count = len(parts)
	held = _CURSORS.get(root)
	if held.__class__ is _HeldDirs:
		names = held.names
		if len(names) == count + 1 and names[1:] == parts:
			# the cursor already stands at path (a wide directory's landings one after another, a finish's parent): no walk
			return held.fds[-1]
	elif isinstance(held, _Refused):
		raise _Refused(held.before, held.after, said=True, note=held.note)
	if source_file is not None:
		source = os.path.dirname(os.path.abspath(source_file))
	if held is None:
		pinned = NAMED_IDS.get(root)
		if make and pinned is None:
			_makedirs(root, exist_ok=True)
		if not _DIR_FD_WALK:
			if root not in _BY_PATH:
				# Once a process in a run, as 9.87's door looked at the destination once (_BY_PATH): a stat for each level of each
				# landing is 8 calls a file at depth 6.
				is_dir = os.path.isdir(root)
				if not make and not is_dir:
					return None
				if pinned is not None and is_dir:
					st = os.stat(root)
					if (st.st_dev, st.st_ino) != pinned:
						refusal = _CURSORS[root] = _pin_refused(root)
						raise refusal
				if is_dir:
					_BY_PATH[root] = True
			return _door_by_path(root, parts, make, source)
		try:
			fd = os.open(root, _HOLD_PATH_FLAGS if _PATH_FDS else _HOLD_READ_FLAGS)
		except OSError as e:
			if _by_path_error(e):
				return _door_by_path(root, parts, make, source)
			if not make and e.errno in (errno.ENOENT, errno.ENOTDIR):
				return None
			raise
		if pinned is not None:
			try:
				st = os.fstat(fd)
			except BaseException:
				os.close(fd)
				raise
			if (st.st_dev, st.st_ino) != pinned:
				os.close(fd)
				refusal = _CURSORS[root] = _pin_refused(root)
				raise refusal
		held = _CURSORS[root] = _HeldDirs(fd)
	names, fds = held.names, held.fds
	depth, below = 0, len(fds) - 1  # the levels held below the root
	shared = count if count < below else below
	while depth < shared and names[depth + 1] == parts[depth]:
		depth += 1
	while below > depth:
		os.close(fds.pop())  # held.truncate(depth), inline: the levels not shared with path
		names.pop()
		below -= 1
	if depth == count:
		return fds[-1]
	budget = _CURSORS_RUN[1]
	flags = (_HOLD_PATH_FLAGS if _PATH_FDS else _HOLD_READ_FLAGS) | _O_NOFOLLOW
	for index in range(depth, count):
		# the root and index levels held here (this cursor's, where it is the only one)
		if budget is not None and (index + 1 if len(_CURSORS) == 1 else
				sum(len(other.fds) for other in _CURSORS.values() if isinstance(other, _HeldDirs))) >= budget:
			return _door_by_path(os.path.join(root, *parts[:index]), parts[index:], make, source)
		try:
			fd = os.open(parts[index], flags, dir_fd=fds[-1])  # a directory there: what nearly every level is
		except OSError as e:
			# what is there, or the error, looked at by the rules (_door_step, which takes this open as its first)
			current = os.path.join(root, *parts[:index + 1])
			try:
				fd = _door_step(fds[-1], parts[index], current, make, source, len(parts) - 1 - index, first=e)
			except OSError as e:
				if _by_path_error(e):
					return _door_by_path(os.path.dirname(current), parts[index:], make, source)
				if e.filename == parts[index]:
					e.filename = current  # a call relative to the held directory names the component alone: messages name its path
				raise
			if fd is None:
				return None
		fds.append(fd)  # held.push, inline; the descriptor first, so whatever is held is closed with the cursor
		names.append(parts[index])
	return fd

def _read_through(path):
	"""None when path, a regular file, reads to its end now (1 MiB reads, discarded), else the error: under -rbw a source that
	fails on read keeps the old copy a rewrite in place would truncate. Anything but a regular file is never read (cp -a makes
	a new node of it)."""
	try:
		if not stat.S_ISREG(os.stat(path).st_mode):
			return None
		with open(path, 'rb', buffering=0) as f:
			while f.read(1 << 20):
				pass
	except OSError as e:
		return e
	return None

def _claim_device(target, st, named, src_path):
	"""For a block device the operator named (-d), a descriptor of it opened O_EXCL, held until cp has written it: Linux fails
	that with EBUSY for one that is mounted, used as swap, or held by device-mapper, md or LVM, and no mount can start while
	it is held. None for anything else. A plain open by another program (a dd) is not seen."""
	if not (named and st is not None and stat.S_ISBLK(st.st_mode)) or os.name != 'posix':
		return None
	try:
		return os.open(target, os.O_WRONLY | os.O_EXCL | getattr(os, 'O_CLOEXEC', 0))
	except OSError as e:
		if e.errno == errno.EBUSY:
			raise _Refused(f'{target} is in use (mounted, swap, or held by device-mapper, md or LVM): not writing ', ' over it')
		raise

# The full-disk warning (_space_warning), where statvfs's free room is what a copy can take: btrfs, ZFS and bcachefs compress
# or share blocks, NFS, SMB, Lustre and GPFS report pooled space, overlay hides what is below it.
_SPACE_TYPES = frozenset(('ext2', 'ext3', 'ext4', 'xfs', 'tmpfs'))
# One slot per destination filesystem that warns in a run; past them one warns once per file: it bounds extra lines only.
_SPACE_SLOTS = 64
# A run's slots, shared by its copy workers (lock, slots, the Array for a pool's initializer or None); None outside a run.
_SPACE_WARNED = None
_MOUNT_TYPES = {}  # (major, minor): its type, per process (_mount_type)

def _space_share():
	"""New slots for a run, or None where nothing can be shared. Forked workers (Python 3.6 to 3.13 on Linux) inherit an
	anonymous shared mapping and its lock, which leave no file (an Array on 3.6 and 3.7 leaves a pymp- directory when stopped,
	and 3.6's takes no 'Q'); others (forkserver, 3.14's default; spawn) get an Array through the initializer (_copy_pool)."""
	with contextlib.suppress(OSError, ImportError, ValueError, TypeError):
		if multiprocessing.get_start_method() == 'fork':
			import mmap
			return multiprocessing.Lock(), memoryview(mmap.mmap(-1, 8 * _SPACE_SLOTS)).cast('Q'), None
		if sys.version_info >= (3, 7):
			array = multiprocessing.Array('Q', _SPACE_SLOTS)
			return array.get_lock(), array.get_obj(), array
	return None

def _init_space_share(array):
	global _SPACE_WARNED
	_SPACE_WARNED = (array.get_lock(), array.get_obj(), array)

def _copy_pool(max_workers):
	"""The pool for jobs that may run copy_file, its workers sharing the run's slots (forked ones inherit them). Asked here, in
	the parent and outside the pool: how cp writes a held file (_held_route), which its workers are handed (_submit_task), so
	none makes a probe file or runs a cp for it (an early Ctrl-C met each worker's probe, and left its file)."""
	_held_route()
	return _pool(max_workers, space=True)

def _mount_type(dev):
	"""dev's filesystem type (_mountinfo_entries), None where no mount lists it (off Linux, a btrfs subvolume's st_dev): read
	once per process and again at a miss (a mount made since), and the miss is kept."""
	key = (os.major(dev), os.minor(dev))
	if key not in _MOUNT_TYPES:
		_MOUNT_TYPES.update((entry['devnum'], entry['fstype']) for entry in _mountinfo_entries())
		_MOUNT_TYPES.setdefault(key, None)
	return _MOUNT_TYPES[key]

def _keeps_even_seconds_only(path, dev):
	"""Whether path's filesystem (dev: its st_dev) is a FAT, which keeps a file's time to 2 seconds. One that cannot be asked is none."""
	try:
		return (_statfs_type(path) if sys.platform == 'darwin' else _mount_type(dev)) in ('vfat', 'msdos')
	except (OSError, ImportError, AttributeError):  # (Windows has no st_dev to ask by)
		return False

def _claim_space(dev):
	"""True when this process prints dev's warning: the run's first claim of it, across its workers. Without slots, with all
	taken, or without the lock within 1 s (far longer than a scan of them takes: a holder died, and printing again beats
	hanging the copy), it prints each time."""
	share = _SPACE_WARNED
	if share is None or not share[0].acquire(timeout=1):
		return True
	try:
		slots, mark = share[1], dev + 1  # 0 is an empty slot
		for index in range(len(slots)):
			if slots[index] in (0, mark):
				claimed, slots[index] = slots[index] == 0, mark
				return claimed
		return True
	finally:
		share[0].release()

def _space_warning(target, src_path, free, need, old):
	"""Before cp writes target, whose directory has free bytes, less than need (src_path's allocated size): one line per
	filesystem in a run, then cp tries, as GNU cp does; nothing is refused, and the exit code is the copy's. old: the room an
	old copy that cp frees first holds (in place), else 0. Only for _SPACE_TYPES, and not on an XFS the source is on too (cp may
	clone it: GNU cp 9 does by default; ext and tmpfs never clone). A 'Space warning' (code 0) in ERRORS too, which a task hands back, repeated at the run's end.
	The line is written at once, before cp, in a pool task too (not with the task's lines, which come with its job's result)."""
	directory = os.path.dirname(os.path.abspath(target))
	try:
		dev = os.stat(directory).st_dev
		kind = _mount_type(dev)
		if kind not in _SPACE_TYPES or (kind == 'xfs' and dev == os.lstat(src_path).st_dev) or not _claim_space(dev):
			return
	except OSError:
		return
	start = f'Space warning: {directory} has {format_bytes(free)}B free, less than the {format_bytes(need)}B that {src_path} needs'
	end = 'hpcp copies anyway, as cp does; other files short of room on this filesystem are not warned about again.'
	if old > 0 and need <= free + old:
		text = (f"{start}; it fits only by reusing its old copy's room, which cp frees first, so if another writer takes that "
			f'room the copy fails and the old copy is lost (the source is kept). {end}')
	else:
		lost = "a rewrite's old copy stays (-wb)" if WRITE_BESIDE else "a rewrite's old copy is lost"
		text = f'{start}, so it may not fit; if the disk runs out the copy fails, and {lost} (the source is kept). {end}'
	# Before cp, off the open progress line, in one write. The parent (and -s) knows where its progress line is open: _line. A
	# pool task does not, and its lines wait for its job to return (_settled), after the copy this one warns about (9.97's first
	# build): it writes at once, as 9.96 did, from its line start (_task_line_start). Stdout is flushed on its own: with stdout
	# closed (>&-) 10.00 skipped the warning with it.
	if _IN_TASK:
		_flush(sys.stdout)
		with contextlib.suppress(Exception):
			sys.stderr.write(_task_line_start() + text + '\n')
			sys.stderr.flush()
	else:
		_line(text + '\n')
	ERRORS.append(text)

def _repeat_space_warnings():
	"""At a run's end: its space warnings again, each once, then out of ERRORS, so a run with nothing else ends 'Done.'. With stdout
	closed (>&-) 10.00's flush of it raised here: the run ended 1 with a traceback."""
	warnings = list(dict.fromkeys(error for error in ERRORS if error.startswith('Space warning:')))
	if warnings:
		ERRORS[:] = [error for error in ERRORS if not error.startswith('Space warning:')]
		_flush(sys.stdout)
		print('\n'.join(['', 'Space warnings in this run (repeated from above):'] + warnings), file=sys.stderr)

def _cp_to(command, src_path, target, space=None, base=None, src_fd=None):
	"""cp src_path to target by name (a first copy; a FIFO or device the operator named, written through); its size. base:
	the door's result for its directory (None: its path), cp given the landing below it (_io). src_fd: _cp_source. A part it
	leaves goes (_remove_what_failed)."""
	base = os.path.dirname(target) if base is None else base
	name = os.path.basename(target)
	if space is not None:
		_space_warning(target, src_path, space[0], space[1], 0)
	given = _cp_io(base, name, target)
	before = _copy_state(base, name)
	command, src_fds = _cp_source(command, src_path, src_fd)
	try:
		run_command_in_multicmd_with_path_check(command + [given], quiet=True, strict=True, pass_fds=_io_fds(base, given, target) + src_fds)
	except BaseException as e:
		_remove_what_failed(base, name, before)
		_cp_failed(e, given, target, src_path, src_fds)
	return get_file_size(*_at(base, name), **_fd_of(base))

# A landing opened to be written in place: never through a link put there (ELOOP), never waiting on a FIFO (ENXIO) or a
# lease (EAGAIN), not inherited by cp; no O_TRUNC (cp truncates it).
_LANDING_FLAGS = os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_CLOEXEC', 0)
_HELD = [None, None]  # (pid, _held_route's answer): asked once per process, so a forked worker asks for itself
_HELD_GIVEN = None  # (_held_route's answer,), a worker's, handed by its parent's task (_submit_task): the worker asks no cp
# The name under which cp opens a descriptor it inherited (pass_fds): its own process's, so no other process's /proc is asked.
_HELD_NAME = '/dev/fd/%d' if sys.platform == 'darwin' else '/proc/self/fd/%d'

# Where the held-file probe makes its two files (_held_route): tempfile's candidates after the environment's, in its order,
# then the working directory.
_TEMP_DIRS = ('/tmp', '/var/tmp', '/usr/tmp')

def _temp_candidates():
	"""The directories the held-file probe tries, in tempfile.gettempdir's order: tempfile.tempdir alone when a program set it
	(gettempdir returns it untried); else TMPDIR, TEMP and TMP, then _TEMP_DIRS, then the working directory."""
	if tempfile.tempdir is not None:
		return [tempfile.tempdir]
	found = [os.environ[name] for name in ('TMPDIR', 'TEMP', 'TMP') if os.environ.get(name)]
	found.extend(_TEMP_DIRS)
	with contextlib.suppress(OSError):
		found.append(os.getcwd())
	return [os.path.abspath(directory) for directory in found]

def _held_route():
	"""How cp writes a file this process holds open, through the descriptor it inherits (_HELD_NAME): 'c' when its write leaves
	the file at the source's size (Linux reopens /proc/self/fd/N and truncates; macOS's copyfile truncates after its copy),
	'cb' when it writes through it but leaves an old tail (a dup opened without truncating: hpcp empties the held file before
	each cp), None when it does not: cp then gets the name, as 9.84 gave it. Asked once per process by doing it: cp, with the
	run's flags, copies a 1-byte source holding c onto a held file holding ab, which is read back (a pool's workers are
	handed their parent's answer, _HELD_GIVEN, and ask nothing). Only on Linux with GNU cp (BusyBox's makes every destination
	anew) and on macOS; elsewhere None. A cp that times out or cannot start keeps no answer (asked again at the next copy, as
	cp_supports_sparse); a cp that fails or writes elsewhere, or no directory to make the files in (_temp_candidates), is
	None. The source is made where the first candidate takes it, and the held file beside it with no name (O_TMPFILE), or
	named and unlinked at once where it cannot be (a kernel before 3.11, which ignores the flag; a filesystem without it;
	macOS), as tempfile.TemporaryFile does. Each is held by C as it is made (_create), and each name made goes whatever
	happens: tempfile's own calls left their files to a stop landing between its create and its unlink (gettempdir's test
	file, mkstemp's; 9.87 deferred stops there, for hpcp's own handler only)."""
	pid = os.getpid()
	if _HELD[0] == pid:
		return _HELD[1]
	if _HELD_GIVEN is not None:
		return _HELD_GIVEN[0]
	_HELD[:] = [pid, None]
	if sys.platform.startswith('linux'):
		gnu = cp_supports_sparse()
		if gnu is None:
			_HELD[0] = None  # cp gave no answer: asked again at the next copy
			return None
		if not gnu or not os.path.isdir('/proc/self/fd'):
			return None
	elif sys.platform != 'darwin':
		return None
	# Each name is set before its create, and removed as soon as it has served: by the finally only where a stop or an error
	# came first (a stop that lands in a finally the run reached normally cuts it), and then only once the create has stored its
	# descriptor (_create).
	source = held_name = None
	sources, helds = [], []
	try:
		for directory in _temp_candidates():
			source = os.path.join(directory, 'hpcp-held-probe-%d-%s' % (pid, uuid.uuid4().hex[:16]))
			try:
				_create(directory, os.path.basename(source), _NEW_FILE_FLAGS, 0o600, sources)
				# Written here: a full filesystem makes the name but takes no byte, and the next candidate is tried, as
				# tempfile.gettempdir tries its candidates by writing (9.87 went on to /var/tmp where /tmp was full).
				os.write(sources[-1], b'c')
				break
			except OSError:
				if sources:
					with contextlib.suppress(OSError):
						os.unlink(source)
					os.close(sources.pop())
				continue
		else:
			return None  # no directory to make the probe's files in: no route
		try:
			helds.extend(map(functools.partial(os.open, flags=os.O_TMPFILE | os.O_RDWR | getattr(os, 'O_CLOEXEC', 0), mode=0o600),
				(directory,)))
		except (AttributeError, OSError):
			held_name = source + '-held'
			_create(directory, os.path.basename(held_name), _NEW_FILE_FLAGS & ~os.O_WRONLY | os.O_RDWR, 0o600, helds)
			os.unlink(held_name)
			held_name = None
		fd = helds[0]
		os.write(fd, b'ab')
		os.lseek(fd, 0, os.SEEK_SET)  # as a landing's fresh descriptor: macOS's /dev/fd/N shares its offset
		# an empty copy takes milliseconds; a cp that hangs this long gets no route (_CP_ASK_TIMEOUT)
		task = multiCMD.run_commands([[_bin('cp'), ('-fX' if _mac_co() else '-f') if CONTENT_ONLY else '-af', source, _HELD_NAME % fd]],
			timeout=_CP_ASK_TIMEOUT, quiet=True, return_object=True, pass_fds=(fd,))[0]
		os.unlink(source)
		source = None
		if task.returncode in _NO_ANSWER:
			_HELD[0] = None
		elif task.returncode == 0:
			_HELD[1] = {b'c': 'c', b'cb': 'cb'}.get(os.pread(fd, 8, 0))
	except Exception:
		pass  # no file to probe with: no route
	finally:
		# The names first: a second stop landing in here cuts what follows it (a descriptor left open in a process that is ending).
		if sources and source is not None:
			with contextlib.suppress(OSError):
				os.unlink(source)
		if helds and held_name is not None:
			with contextlib.suppress(OSError):
				os.unlink(held_name)
		for opened in (sources, helds):
			while opened:
				os.close(opened.pop())
	return _HELD[1]

def _cp_held(command, src_path, target, fd, fst, space, through_link, new=False, base=None, src_fd=None):
	"""cp src_path into target, the regular file with one name this process holds open (fd, fst its fstat); its size. cp
	writes the held file through the descriptor it inherits (_held_route), so a link put at the name since the open is never
	written through; with no route, the name, as in 9.84. The inode stays. A cp that fails or is stopped after it changed the
	file takes the torn name if it is still this file, as 9.84 did, except where a link the operator named led there
	(through_link: kept for the retry, 9.84). -rbw reads the source first; its failure keeps the file (_KeptOld). new: the
	file is one hpcp just made (_cp_made): no -rbw read, no old copy, and a failure takes the name while it leads to
	it. Errors name target, not the descriptor's name. base: the door's result for target's directory (None: its path), where
	the name is looked at and taken, and cp with no route gets the landing below it (_io). src_fd: the source as copy_file
	holds it (_cp_source), which every read here is of. Under -co on macOS (_mac_co) cp gets -X, and the names that belong to
	the content are given through fd (_mac_content_xattrs), as part of the copy: the file's other names, and its ACL, stay as
	they are."""
	base = os.path.dirname(target) if base is None else base
	name = os.path.basename(target)
	src = src_path if src_fd is None else src_fd
	if READ_FIRST and not new:
		failed = _read_through(_source_io(src)[0])
		if failed is not None:
			raise _KeptOld(f'{src_path} failed on read ({_why(failed)})')
	if space is not None:
		_space_warning(target, src_path, space[0], space[1], 0 if new else fst.st_blocks * 512)
	route = _held_route()
	held = _HELD_NAME % fd if route else None
	given = held or _cp_io(base, name, target)
	if route == 'cb' and not new:
		os.ftruncate(fd, 0)  # cp's open will not truncate it, and a shorter source would leave the old tail
	content_names = _mac_co()
	if content_names:
		# cp -X copies the data and com.apple.quarantine and no other xattr: the old file's names stay as they are, and hpcp gives
		# it the source's names that belong to the content, through fd
		command = [command[0], command[1] + 'X'] + command[2:]
	command, src_fds = _cp_source(command, src_path, src_fd)
	try:
		run_command_in_multicmd_with_path_check(command + [given], quiet=True, strict=True,
			pass_fds=((fd,) if held else _io_fds(base, given, target)) + src_fds)
		if content_names:
			# part of the copy: a name that cannot be given (an SMB share without named streams takes no resource fork) fails
			# it, as cp -f's own copy of the xattrs failed it in 9.97, with the same cleanup below
			try:
				_mac_content_xattrs(src_path, fd)
			except OSError as e:
				raise RuntimeError(f"the source's xattrs that belong to its content cannot be given to it ({_why(e)})") from e
	except BaseException as e:
		with contextlib.suppress(OSError):
			now, named = os.fstat(fd), os.lstat(*_at(base, name), **_fd_of(base))
			if (not through_link and (new or (now.st_size, now.st_mtime_ns, now.st_ctime_ns) != (fst.st_size, fst.st_mtime_ns, fst.st_ctime_ns))
					and (named.st_dev, named.st_ino) == (fst.st_dev, fst.st_ino)):
				os.unlink(*_at(base, name), **_fd_of(base))
		_cp_failed(e, given, target, src_path, src_fds)
	if CONTENT_ONLY and not new and hasattr(os, 'geteuid') and fst.st_uid == os.geteuid() != 0:
		# The set-ID bits a write by its owner clears (_write_clears) go, as a plain write leaves them: macOS's cp (copyfile's
		# data copy) puts back the mode it found once its writes have cleared them. Only an owner can have had them put back.
		now, cleared = stat.S_IMODE(os.fstat(fd).st_mode), _write_clears(stat.S_IMODE(fst.st_mode))
		if now & cleared:
			os.fchmod(fd, now & ~cleared)
	if not CONTENT_ONLY and not new:
		_remove_stale_xattrs(src, fd)
		if held is not None:
			_label_like(src, fd)
	return os.fstat(fd).st_blocks * 512

# A file hpcp makes for cp to write (_cp_made: a first copy, the beside route's new file): never through a link or onto a
# name there.
_NEW_FILE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)

def _new_file_mode(src_st):
	"""The mode a file hpcp makes for cp starts with (_cp_made): 0600 for cp -a, which gives it the source's mode through the
	descriptor when it ends (no reader sees it wider than the source); under -co (cp -f, which keeps an existing file's mode)
	the source's permission bits, which the umask and a default ACL then make what cp -f makes."""
	return stat.S_IMODE(src_st.st_mode) & 0o777 if CONTENT_ONLY and src_st is not None else 0o600

def _create(base, name, flags, mode, opened):
	"""Make name in base (a directory's descriptor, or its path: _at) with flags (O_CREAT | O_EXCL ...) and mode, its
	descriptor appended to opened (a list) by C: list.extend over map stores what os.open returns before Python runs another
	instruction, so a stop's handler (hpcp's _stop, or Python's own in a program that imports hpcp) never lands between the
	create and the store, where `fd = os.open(...)` loses the descriptor and leaves the file. The caller's cleanup closes
	and removes what opened holds."""
	opened.extend(map(functools.partial(os.open, flags=flags, mode=mode, **_fd_of(base)), _at(base, name)))
	return opened[-1]

def _drop_made(base, name, made):
	"""Remove name in base (_at) while it still leads to made, the file hpcp made there (its fstat): never what was put there
	since."""
	with contextlib.suppress(OSError):
		named = os.lstat(*_at(base, name), **_fd_of(base))
		if (named.st_dev, named.st_ino) == (made.st_dev, made.st_ino):
			os.unlink(*_at(base, name), **_fd_of(base))

def _drop_inherited_acl(fd):
	"""Take off the new file fd is open on the POSIX ACL entries its directory's default ACL gave it (Linux; nothing where there
	are none, or no ACLs): a plain copy's permissions are its source's alone, which cp -a sets as it ends."""
	with contextlib.suppress(OSError, AttributeError):
		os.removexattr(fd, 'system.posix_acl_access')

def _cp_made(command, src_path, target, src_st, space, base=None, src_fd=None, private=False):
	"""cp src_path, a regular file, into target, a new file hpcp makes for it (O_EXCL: never through a link put at the name;
	FileExistsError when a name is there) and cp writes through its own descriptor (_cp_held): (that descriptor, still open
	for the caller to close, the made file's fstat, the size). A failure removes the made file while its name still leads to
	it.
	A plain run gives the new file the source's SELinux label (_label_like) before cp writes it, and takes off the ACL entries
	its directory gave it (_drop_inherited_acl); cp -a gives it the owner once it has written: given first, the data would be
	charged to the owner while it is written (XFS enforces an owner's or a group's quota on a root write, not on root's
	chown: a user, or a group, at the hard limit got Disk quota exceeded where 9.86 completed). A mode its owner cannot write
	(-co's 0444 source, a umask taking owner write) has owner write while cp writes, which cp's reopen needs; -co puts the
	mode back. base: the door's result for target's directory (None: its path), which the file is made in. src_fd: the source
	as copy_file holds it (_cp_source). private: the file starts at mode 0600 under -co too, for a caller that gives it its
	mode once it is whole (_cp_beside's _carry_over)."""
	base = os.path.dirname(target) if base is None else base
	name = os.path.basename(target)
	src_st = src_st or os.lstat(src_path)
	# the descriptor, held from its create on (_create): a stop's cleanup below always finds the file it made
	opened, made = [], None
	try:
		fd = _create(base, name, _NEW_FILE_FLAGS, 0o600 if private else _new_file_mode(src_st), opened)
		made = os.fstat(fd)
		if not CONTENT_ONLY:
			_label_like(src_path if src_fd is None else src_fd, fd)
			_drop_inherited_acl(fd)
		narrow = not made.st_mode & stat.S_IWUSR
		if narrow:
			os.fchmod(fd, stat.S_IMODE(made.st_mode) | stat.S_IWUSR)
		size = _cp_held(command, src_path, target, fd, made, space, False, new=True, base=base, src_fd=src_fd)
		if narrow and CONTENT_ONLY:
			os.fchmod(fd, stat.S_IMODE(made.st_mode))
		return fd, made, size
	except BaseException:
		if opened:
			if made is None:
				# stopped before the fstat stored it
				with contextlib.suppress(OSError):
					made = os.fstat(opened[0])
			if made is not None:
				_drop_made(base, name, made)
			os.close(opened.pop())
		raise

def _cp_new(command, src_path, target, src_st, space, base=None, src_fd=None):
	"""A first copy (nothing at target) of a regular source, where cp writes a held file (_held_route): made by hpcp in base
	(the door's result for its directory) and written through cp's own descriptor (_cp_made). FileExistsError when a name
	appeared there since the look, for the caller to look again."""
	fd, _, size = _cp_made(command, src_path, target, src_st, space, base, src_fd)
	os.close(fd)
	return size

def _label_like(src, fd):
	"""The source's SELinux label (src: its path, or its descriptor: _source_io) on fd, a held file cp -a writes through its
	descriptor's name (after a rewrite, before a first copy). cp -a gives an existing destination the source's label by name
	(lsetfilecon, coreutils 8.22 on), which through /proc/self/fd/N reaches the /proc link, not the file, and it says nothing
	when that fails; by name (9.84) and on a new file (9.85) the label came along.
	Set through the descriptor, only where it differs, and as cp -a does it: silently where it cannot be (no label, not
	permitted, a filesystem that labels itself)."""
	src, how = _source_io(src)
	with contextlib.suppress(OSError, AttributeError):
		label = os.getxattr(src, 'security.selinux', **how)
		if os.getxattr(fd, 'security.selinux') != label:
			os.setxattr(fd, 'security.selinux', label)

_OWNERS_KEPT = {}  # {(st_dev, uid, gid, mode bits): _keeps_owner's answer}, per process
_OWNERS_GIVEN = {}  # {st_dev: the owner that a new file of this run has there (None: not known yet)}, for a filesystem that did not take another

def _keeps_owner(base, dev, uid, gid=-1, bits=0):
	"""Whether the filesystem base (a directory's descriptor or path; dev its st_dev) is on keeps uid as a file's owner, gid (-1: not
	asked) as its group, and bits (set-ID, sticky) in its mode. One that gives every file the mount's owner (vfat, ntfs-3g, CIFS with
	uid=) or changes the owner it is given (an NFS export that squashes) does not: there a new file has the owner that the
	filesystem gives (_OWNERS_GIVEN), whoever's it is.
	Asked by doing it, once a process for each filesystem and owner: an empty file of mode 0600 made there, given to them, and
	removed. Where none can be made the answer is for this file alone: no where root is refused (EACCES: a server takes it for another
	user), else yes, and the copy that follows says why. A no is said once a run."""
	kept = _OWNERS_KEPT.get((dev, uid, gid, bits))
	if kept is None:
		kept, name, opened = True, '.hpcp-owner-probe-%d-%s' % (os.getpid(), uuid.uuid4().hex), []
		try:
			fd = _create(base, name, _NEW_FILE_FLAGS, 0o600, opened)
			given = os.fstat(fd).st_uid
			with contextlib.suppress(OSError):
				os.fchown(fd, uid, gid)
				if bits:
					os.fchmod(fd, 0o600 | bits)
			now = os.fstat(fd)
			kept = _OWNERS_KEPT[dev, uid, gid, bits] = now.st_uid == uid and gid in (-1, now.st_gid) and now.st_mode & bits == bits
			if now.st_uid != uid:
				_OWNERS_GIVEN[dev] = given
		except OSError as e:
			if e.errno == errno.EACCES:
				kept = False
				_OWNERS_GIVEN.setdefault(dev, None)
		finally:
			if opened:
				_drop_made(base, name, os.fstat(opened[0]))
				os.close(opened.pop())
			else:
				# Linux can refuse the very file that it has just made: in a folder like /tmp on an export that maps root, it is
				# another user's (fs.protected_regular). The name is nobody else's.
				with contextlib.suppress(OSError):
					os.unlink(*_at(base, name), **_fd_of(base))
		if not kept:
			_line('Note: a destination does not keep the owners, or the set-ID bits, that the sources have (a FAT, or a server that maps '
				'users): what is copied there has the owner it gives, and no set-ID bit for another; a copy of another user\'s that is there '
				'and looks the same stays as it is\n', sys.stdout, note=True)
	return kept

def _takes_data_only(base, st, named, src_st, again=False):
	"""Whether cp writes the data alone (cp -f) and hpcp gives the rest (_settle_identical, which knows what cannot be given): for a
	regular source of a root run, where the filesystem of base, the landing's directory, does not keep its owner, its group or its
	set-ID and sticky bits (_keeps_owner). There cp -a writes the file whole and fails, as if it had not. st, named: the landing's
	look (_landing_of). GNU cp's rule: nothing is asked for another. Nor for a landing that has the owner and group already, but where the
	filesystem is known to give its own, or cp has failed (again): the new file that takes the landing's place has another owner there."""
	if (CONTENT_ONLY or os.name != 'posix' or os.geteuid() != 0 or src_st is None or not stat.S_ISREG(src_st.st_mode) or
			named and st is not None and not stat.S_ISREG(st.st_mode) or not cp_supports_sparse()):
		return False
	owner, bits = (src_st.st_uid, src_st.st_gid), stat.S_IMODE(src_st.st_mode) & ~0o777
	if st is not None and (st.st_uid, st.st_gid) == owner and not (again or bits or st.st_dev in _OWNERS_GIVEN):
		return False
	try:
		return not _keeps_owner(base, os.stat(base).st_dev, *owner, bits=bits)
	except OSError:
		return False  # a directory that is not there is the copy's to name

def _chmod(path, mode, call='chmod', **how):
	"""os.chmod (call: or os.fchmod), without the set-ID and sticky bits on a filesystem that takes none (vfat, exFAT: EPERM)."""
	try:
		getattr(os, call)(path, mode, **how)
	except PermissionError:
		if not mode & ~0o777:
			raise
		getattr(os, call)(path, mode & 0o777, **how)

def _needs_new_file(src_path, src_st, st, base, src_fd=None, identical=False):
	"""Why the regular file at a landing (st) is not given what a root run gives a copy (its source's owner, mode and
	capabilities) but replaced by a new file beside it (_cp_beside), or None. identical: the skip check took it for its source's.
	- Its source has a set-user-ID or set-group-ID bit, or a file capability: what gets those is a file the run wrote, which no
	  one had open before. An identical one stays where it has the source's owner, group and set-ID bits already
	  (_settle_identical asks for the capability). Not where the filesystem keeps no owners (_keeps_owner): none is given there.
	- It is to be written anew on a server that maps root, and has another owner than the run's files get there (_OWNERS_GIVEN): its
	  mode could not be given, and the data would stay as open as the file is.
	Whose it is decides nothing else: the skip check is trusted, and -fh is there for copies that others may change.
	None for a run that is not root's, which gives no one else's rights, and under -co, which gives none."""
	if CONTENT_ONLY or os.name != 'posix' or os.geteuid() != 0:
		return None
	set_id, bits, why = stat.S_ISUID | stat.S_ISGID, src_st.st_mode & (stat.S_ISUID | stat.S_ISGID), None
	if bits and not (identical and (st.st_uid, st.st_gid, st.st_mode & set_id) == (src_st.st_uid, src_st.st_gid, bits)):
		why = 'its source has a set-user-ID or set-group-ID bit'
	elif not identical and _capability(src_path if src_fd is None else src_fd):
		why = 'its source has a file capability'
	elif identical or st.st_uid == src_st.st_uid and st.st_dev not in _OWNERS_GIVEN:
		return None
	if _keeps_owner(base, st.st_dev, src_st.st_uid, bits=bits):
		return why
	if identical or st.st_uid == _OWNERS_GIVEN.get(st.st_dev, st.st_uid):
		return None
	return f'it belongs to uid {st.st_uid}, and a root run is another user there'

def _capability(src):
	"""The file capability (security.capability, Linux) of src, a source's path or descriptor (_source_io); None where it has
	none, or cannot be asked."""
	src, how = _source_io(src)
	with contextlib.suppress(OSError, AttributeError):
		return os.getxattr(src, 'security.capability', **how)
	return None

def _in_place_hint(target, st, src_path, base=None, src_st=None, src_fd=None):
	"""Under -wb, the end of a failed rewrite's reason where the default would have written it in place (one name, and it
	opens for writing: asked by opening it in base, the door's result for its directory, nothing written; a regular
	source, as cp -a makes the rest anew; and no new file asked for by _needs_new_file)."""
	if (WRITE_BESIDE and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and _regular_source(src_path, src_st) and
			(src_st is None or not _needs_new_file(src_path, src_st, st, base or os.path.dirname(target), src_fd))):
		base = os.path.dirname(target) if base is None else base
		with contextlib.suppress(OSError):
			os.close(os.open(*_at(base, os.path.basename(target)), _LANDING_FLAGS, **_fd_of(base)))
			return '; without -wb it would be written in place'
	return ''

def _cp_beside(command, src_path, target, st, why, space, src_st=None, base=None, src_fd=None):
	"""cp src_path to a new name beside target, write it to disk and rename it over target once whole; its size. st: what is
	at target (lstat, or the held file's fstat); why: why it goes beside (None for a non-file); src_fd: _cp_source. Never in
	place: a failure keeps what is there, a file as _KeptOld (190) naming why and what failed, a FIFO, socket, device or link as _Refused
	(213). Under -co the new file gets the old one's owner, group, mode, carried xattrs and FAT bits (where they cannot be
	carried: one name keeps its old copy, 190; other names get a file the runner owns, and keep the old content). base: the
	door's result for target's directory (None: its path): the new name is made, looked at and renamed in it, and a call
	with no dir_fd form goes below it (_io). On macOS under -co (_mac_co), for a regular source, the old file is read through a
	descriptor (_mac_open_old), never its path: the names that stay with the file and its ACL go to the new file (_co_carry,
	_carry_over), and the new file takes the source's names that belong to the content (_cp_held); an old file that may not be
	read (macOS reads xattr names only with read permission: a 0200 or 0000 file) is one whose metadata cannot be carried. A
	node source (FIFO, device) is made anew by cp -a: on macOS and the BSDs (no os.listxattr) it gets none of the old file's names
	or ACL (_co_carry by path: {}); on Linux _co_carry by path carries them."""
	base = os.path.dirname(target) if base is None else base
	name = os.path.basename(target)
	regular = stat.S_ISREG(st.st_mode)
	# (On macOS a node source is made anew by cp -a and given nothing of the old file's names: no reason to open the old file, or to
	# refuse one that may not be read.)
	mac = CONTENT_ONLY and regular and _mac_co() and _regular_source(src_path, src_st)
	old = _mac_open_old(base, name, st) if mac else None
	try:
		carried = _co_carry(old if mac else _io(base, name, target), st, base) if CONTENT_ONLY and regular else None
		if CONTENT_ONLY and regular and carried is None and st.st_nlink < 2:
			cause = ('its xattrs cannot be read without read permission' if mac and old is None and os.geteuid() in (0, st.st_uid)
				else 'its owner, group or an xattr cannot be given to a new file')
			raise _KeptOld(f'{why}; {cause}{_in_place_hint(target, st, src_path, base, src_st, src_fd)}')
		if space is not None:
			_space_warning(target, src_path, space[0], space[1], 0)
		temp, renamed, what = _temp_sibling(target), False, 'the new copy beside it failed: %s'
		tname = os.path.basename(temp)
		# A regular source's new file is made by hpcp and written by cp through its descriptor (_held_route), and what follows goes
		# through that descriptor too: a second name of another file put at the temporary name is never what hpcp holds. A node
		# source is made by cp -a (mknod), by name.
		fd = None
		try:
			try:
				if _regular_source(src_path, src_st) and _held_route():
					# (private: what the old file's readers may not see before the new one has its mode, _carry_over)
					fd, made, _ = _cp_made(command, src_path, temp, src_st, None, base, src_fd, private=carried is not None)
				else:
					given = _cp_io(base, tname, temp)
					command, src_fds = _cp_source(command, src_path, src_fd)
					try:
						run_command_in_multicmd_with_path_check(command + [given], quiet=True, strict=True, pass_fds=_io_fds(base, given, temp) + src_fds)
					except BaseException as e:
						_cp_failed(e, given, temp, src_path, src_fds)
				attributes = None
				if carried is not None:
					what = 'its owner, group or an xattr cannot be given to the new copy (%s)'
					_carry_over(st, temp, carried, fd, base, stat.S_IFMT((src_st or os.lstat(src_path)).st_mode), old)
					attributes = _fat_attributes(*_at(base, name), **_fd_of(base))
				elif fd is None and not CONTENT_ONLY:
					_remove_stale_xattrs(src_path, _io(base, tname, temp))  # (one hpcp made has none: _drop_inherited_acl)
				# Renamed unsynced, a power cut could leave nothing where the old copy was.
				what = 'the new copy cannot be written to disk (%s)'
				if fd is None:
					_fsync_file(temp, base, tname)
				else:
					try:
						os.fsync(fd)
					except OSError as e:
						if e.errno not in _NO_FSYNC:
							raise
				what = 'it could not be replaced by the new copy (%s)'
				if fd is not None:
					# the rename is by name: something put there since (a user who can write the directory) is not renamed over
					# the old copy
					now = os.lstat(*_at(base, tname), **_fd_of(base))
					if (now.st_dev, now.st_ino) != (made.st_dev, made.st_ino):
						raise OSError(errno.EEXIST, 'something else was put at its name', temp)
				os.rename(*_at(base, tname), *_at(base, name), **({'src_dir_fd': base, 'dst_dir_fd': base} if isinstance(base, int) else {}))
				renamed = True  # nothing left to discard: an unlink of the gone name costs a round trip on NFS
			except Exception as e:
				if not regular:
					parent = os.path.dirname(target)
					raise _Refused(f'cannot replace the {_kind_of(st)} {target} ({parent}: {_why(_shown(e, parent, base))}): not writing ',
						f' into it; make {parent} writable, or remove {target}')
				raise _KeptOld(f'{why}; {what % _why(_shown(e, os.path.dirname(target), base))}{_in_place_hint(target, st, src_path, base, src_st, src_fd)}')
			# Relative to the directory the door holds, as the rename: by its path (Linux without /proc), a directory on the way
			# swapped for a link led them elsewhere (9.93).
			if attributes is not None and attributes != _fat_attributes(*_at(base, name), **_fd_of(base)):
				_set_fat_attributes(*_at(base, name), attributes, target, **_fd_of(base))
			return get_file_size(*_at(base, name), **_fd_of(base))
		finally:
			if fd is not None:
				os.close(fd)
			if not renamed:
				_discard_temp(temp, base)
	finally:
		if old is not None:
			os.close(old)

def _cp_once(src_path, dest_path, cp_flags, sparse, space=None, look=None, src_st=None, base=None, landing=None, src_fd=None):
	"""One attempt at copying src_path to dest_path (copy_file); the size copied. Raises _Refused for what this run will not
	write, _KeptOld for a rewrite that kept what is there. space: (free, need) when the room is short (_space_warning). By
	what is at the landing (_landing_of): nothing, or a FIFO or device the operator named: cp writes the name (_cp_to). A
	regular file with one name that opens for writing, of a regular source: in place, through the held file (_cp_held); a
	running program too on macOS, which has no ETXTBSY and keeps the running process's pages (ran on macOS 26.6.2: it ends
	on its old code). Anything else (other names, not writable, a running program on Linux, a source cp makes anew; a FIFO,
	socket, device or link below a destination, never opened), anything the open finds changed since the look, what a root
	run gives a new file only (_needs_new_file), and every rewrite under -wb: beside it, renamed over it once whole
	(_cp_beside); never to cp by name. Under -co on macOS a file hpcp holds takes the source's names that belong to the
	content and keeps its own (_cp_held, _cp_beside); cp by name (_cp_to) gives it all of the source's, as 9.97. look:
	_landing_of(dest_path, base) when the caller just took it (copy_file's first attempt); src_st: the source's lstat; src_fd: a regular source, held since that look, which
	everything the copy takes comes from (_cp_source; None: by its path). base: the door's result for the landing's directory
	(copy_file's), every name below it made, looked at and written relative to it; None: the door is asked here (made, not
	under -ncd). landing: _landing_path(dest_path) as copy_file worked it out once for the file, so a retry's look and a
	re-look go where the first attempt went (a -d link retargeted since is not followed again). An OSError raised out names
	its file by the logical path."""
	try:
		landing = landing or _landing_path(dest_path)
		if base is None:
			directory = os.path.dirname(landing[0])
			base = _dest_directory(directory, make=not NO_CREATE_DIR, source_file=src_path)
			if base is None:
				base = directory
		target, st, named = look or _landing_of(dest_path, base, landing)
		_judge_landing(dest_path, target, st, named)
		data_only = _takes_data_only(base, st, named, src_st, again=look is None)
		command = ["cp", "-f" if data_only else cp_flags] + (["--sparse=always"] if sparse and cp_supports_sparse() else [])
		# A name that appears at a first copy's landing between the look and hpcp's create is looked at again, judged as the
		# first look was, and the route that fits it taken; 3 times, the door's bound for the same race.
		for _ in range(3):
			try:
				size = _cp_landing(command, src_path, dest_path, target, st, named, space, src_st, base, src_fd)
				if data_only and not _settle_identical(src_path, src_st, target, os.lstat(*_at(base, os.path.basename(target)), **_fd_of(base)), base, src_fd, written=True):
					raise OSError(errno.EAGAIN, 'it was replaced as it was copied', target)
				return size
			except FileExistsError:
				target, st, named = _landing_of(dest_path, base, landing)
				_judge_landing(dest_path, target, st, named)
		raise OSError(errno.EAGAIN, 'it kept changing while it was copied', target)
	except OSError as e:
		raise _shown(e, os.path.dirname(os.path.abspath(dest_path)), base)

def _judge_landing(dest_path, target, st, named):
	"""What no look at a landing lets through (_cp_once), at every look: a dangling link the operator named (cp writes through
	none, nor does hpcp: a planted one would have it make directories and a file anywhere), any other link it named that
	_landing_path did not follow to a path, a loop aside, and a directory (cp would copy into it, through whatever is there)."""
	if named and st is None and os.path.islink(dest_path):
		raise _KeptOld(f'{dest_path} is a link to {os.readlink(dest_path)}, which does not exist (cp writes through no dangling link)')
	if named and st is not None and stat.S_ISLNK(st.st_mode):
		# The kernel will not follow it for this run (another user's link in a sticky directory: fs.protected_symlinks), as cp's
		# open meets it; what it leads to has no path; or it appeared at the name after copy_file worked the landing out. The link
		# the operator named stays (/dev/stdout is one, and in a pipeline it leads to a pipe). A loop is replaced, as in 9.85.
		why = 'which leads to something without a path (a pipe, a socket, a removed file), or was put there during the run'
		try:
			os.stat(dest_path)
		except FileNotFoundError:
			why = 'which does not exist (cp writes through no dangling link)'
		except OSError as e:
			why = None if e.errno == errno.ELOOP else f'which cannot be followed ({_why(e)})'
		if why:
			raise _KeptOld(f'{dest_path} is a link to {os.readlink(dest_path)}, {why}')
	if st is not None and stat.S_ISDIR(st.st_mode):
		raise _Refused(f'{target} is a directory, not copying ', ' over it')

def _cp_landing(command, src_path, dest_path, target, st, named, space, src_st, base, src_fd=None):
	"""_cp_once's copy onto target, dest_path's landing, by what its look found there (st, named), relative to base (the door's
	result for its directory). FileExistsError: a first copy's name taken since."""
	held = _claim_device(target, st, named, src_path)
	new_file = None
	try:
		if not _written_beside(st, named):
			if st is None and _regular_source(src_path, src_st) and _held_route():
				return _cp_new(command, src_path, target, src_st, space, base, src_fd)
			if st is None:
				return _cp_to(command, src_path, target, space, base, src_fd)
			if _regular_source(src_path, src_st):
				# Written, and nothing else: -a would give the operator's FIFO or device the source's owner, mode and times, and -f would
				# put a file in the place of one that cannot be opened. (-H changes nothing without -R; it stands where the flags do, _cp_source.)
				command = [command[0], '-H'] + command[2:]
			try:
				return _cp_to(command, src_path, target, None, base, src_fd)
			except Exception as e:
				raise _WrittenThrough(str(e)) from e
		if not WRITE_BESIDE and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and _regular_source(src_path, src_st):
			try:
				fd = os.open(*_at(base, os.path.basename(target)), _LANDING_FLAGS, **_fd_of(base))
			except FileNotFoundError:
				# gone since the lstat: a first copy
				if _held_route():
					return _cp_new(command, src_path, target, src_st, space, base, src_fd)
				return _cp_to(command, src_path, target, space, base, src_fd)
			except BlockingIOError as e:
				# A lease another program holds on it (Samba's oplocks, an NFS server's delegation, fcntl's F_SETLEASE): the open
				# waits for its break, as the skip check's read does, so the inode stays.
				fd = _open_after_lease(base, os.path.basename(target), st)
				if fd is None:
					return _cp_beside(command, src_path, target, st, f'it cannot be opened for writing ({_why(e)})', space, src_st, base, src_fd)
			except OSError as e:
				return _cp_beside(command, src_path, target, st, f'it cannot be opened for writing ({_why(e)})', space, src_st, base, src_fd)
			try:
				st = os.fstat(fd)  # what the descriptor holds decides from here on
				if stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
					new_file = src_st and _needs_new_file(src_path, src_st, st, base, src_fd)
					if not new_file:
						return _cp_held(command, src_path, target, fd, st, space, target != dest_path, base=base, src_fd=src_fd)
			finally:
				os.close(fd)
			# Changed since the lstat (another name, a FIFO someone holds open): beside, never cp by name.
		# Why it goes beside: the start of the reason a failure gives.
		why = ('-wb writes beside it' if WRITE_BESIDE else None if not stat.S_ISREG(st.st_mode) else
			'it has other names, which a write in place would change' if st.st_nlink > 1 else
			new_file or f'{src_path} is no regular file, which cp makes anew')
		return _cp_beside(command, src_path, target, st, why, space, src_st, base, src_fd)
	finally:
		if held is not None:
			os.close(held)

def _open_after_lease(base, name, st):
	"""The landing name in base opened for writing as _cp_landing opens it, but waiting: its non-blocking open met EAGAIN, a
	lease another program holds on the file. What waits is the lease's break (its holder's release, or the kernel's
	lease-break-time, 45 s by default), never a FIFO's writer: the name is held by an O_PATH descriptor, checked to be the
	regular file st looked at, and opened again through its /proc/self/fd entry, which leads to that file and no further, so a
	FIFO put at the name since is never opened. None where it is not that file, the open fails, or there is no /proc (Linux's
	leases are all there is; the caller goes beside, as 9.89 did)."""
	if not _PATH_FDS:
		return None
	try:
		held = os.open(*_at(base, name), os.O_PATH | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0), **_fd_of(base))
	except OSError:
		return None
	try:
		now = os.fstat(held)
		if not stat.S_ISREG(now.st_mode) or (now.st_dev, now.st_ino) != (st.st_dev, st.st_ino):
			return None
		return os.open('/proc/self/fd/%d' % held, _LANDING_FLAGS & ~getattr(os, 'O_NONBLOCK', 0) & ~getattr(os, 'O_NOFOLLOW', 0))
	except OSError:
		return None
	finally:
		os.close(held)

# macOS's cp copies no socket ("cp: X is a socket (not copied)", exit 0; Linux's cp -a makes one, by mknod), and macOS has no call
# that makes one below a held directory (no bindat, and mknod makes no socket for a user there): hpcp copies none on macOS.
_CP_SKIPS_SOCKETS = sys.platform == 'darwin'

def _skipped_socket(path):
	"""True, with the note a walk gives a socket it meets in a tree ('Special file skipped', no error), for a socket the operator
	named where the platform's cp copies none (_CP_SKIPS_SOCKETS): it is no source of a copy, and a move leaves it in place."""
	try:
		if not stat.S_ISSOCK(os.lstat(path).st_mode):
			return False
	except OSError:
		return False
	eprint(f'Special file skipped: {path} is a socket; macOS copies no socket (its cp skips one too), and a move leaves it in place')
	return True

def _regular_source(src_path, src_st=None):
	"""False for a source that cp -a makes anew (a FIFO, socket or device node: it unlinks what is at the landing, and cannot
	unlink a held file's /proc name); a source that is gone is cp's to answer. src_st: its lstat, when the caller has it."""
	try:
		return stat.S_ISREG((src_st or os.lstat(src_path)).st_mode)
	except OSError:
		return True

def _cp_flags(src_path, src_st=None):
	"""How cp copies src_path. Under -co cp -f reads what it is given and writes through what is there, so only a regular file
	goes that way: cp -a makes a new node for anything else and never opens it, so a device is not read to its end and a FIFO
	does not wait for a writer. A source that is gone is cp's to answer."""
	return "-f" if CONTENT_ONLY and _regular_source(src_path, src_st) else "-af"

def _can_open(path, st=None):
	"""False when cp could not read the regular file path. Asked by opening, with the ids cp runs with: access() answers for
	the real uid, and a service with a read capability or a setuid wrapper can open more. Only a regular file: cp -a makes a
	new node for the rest, and opening one is an act of its own (a FIFO's writer wakes, a watchdog arms). No search
	permission on the way answers as a file does. None for one that is gone: on a network filesystem a file copy_file holds
	too, once another client has renamed a new one over it (ESTALE)."""
	try:
		# st: the caller's lstat (its source is no link), else a stat: a link to a file is read as cp -a's caller reads it.
		if stat.S_ISREG((st or os.stat(path)).st_mode):
			os.close(os.open(path, os.O_RDONLY))
	except PermissionError:
		return False
	except OSError as e:
		if e.errno in (errno.ENOENT, errno.ESTALE):
			return None
	return True

def _can_make_node(src_path, dest_paths, src_st=None, bases=None, landings=None):
	"""False when src_path is a device node that this user cannot make, and a destination holds something. cp -a unlinks
	what is there before its mknod, so a user who may not make nodes (not root) would lose the old file and get nothing.
	Asked by doing it: a node of src_path's kind and number is made under a name of its own beside a destination that
	exists, and removed again; PermissionError is the answer. Any other error (EROFS, say) is no answer: the next existing
	destination is asked, and when none answers it is cp's to answer. Nothing is made for a
	source that is no device, or when no destination exists (cp then has nothing to lose). bases: {dest: the door's result
	for its landing's directory} (copy_file's), which each is looked at and asked in; landings: {dest: _landing_path(dest)}
	(copy_file's), whose name is looked up there (a -d link's landing is its target, in the target's directory)."""
	try:
		st = src_st or os.lstat(src_path)
	except OSError:
		return True
	if not (stat.S_ISBLK(st.st_mode) or stat.S_ISCHR(st.st_mode)):
		return True
	bases, landings = bases or {}, landings or {}
	def target(dest):
		return landings[dest][0] if dest in landings else dest
	def held(dest):
		return bases.get(dest) if bases.get(dest) is not None else os.path.dirname(target(dest))
	existing = []
	for dest in dest_paths:
		with contextlib.suppress(OSError):
			os.lstat(*_at(held(dest), os.path.basename(target(dest))), **_fd_of(held(dest)))
			existing.append(dest)
	if not existing:
		return True
	for dest in existing:
		name = '.hpcp-node-probe-%d-%s' % (os.getpid(), uuid.uuid4().hex)
		base = None
		try:
			# Relative to the directory's descriptor where it can be (_ask_names): the name costs its own length. The door's
			# own is never closed here: a dup of it.
			if _PROBE_BY_FD and os.mknod in os.supports_dir_fd:
				base = os.dup(held(dest)) if isinstance(held(dest), int) else os.open(os.path.dirname(target(dest)) or os.curdir, _PARENT_FLAGS)
			else:
				base = held(dest) if not isinstance(held(dest), int) else os.path.dirname(target(dest))
			os.mknod(*_at(base, name), 0o600 | stat.S_IFMT(st.st_mode), st.st_rdev, **_fd_of(base))
		except PermissionError:
			return False
		except OSError:
			# This directory cannot answer (a read-only mount, say); the next destination may.
			continue
		else:
			try:
				os.unlink(*_at(base, name), **_fd_of(base))
			except OSError:
				pass
			return True
		finally:
			if isinstance(base, int):
				os.close(base)
	return True

def _copy_state(base, name):
	"""What is at name in base (_at): its (st_dev, st_ino); None when nothing is there."""
	try:
		st = os.lstat(*_at(base, name), **_fd_of(base))
	except OSError:
		return None
	return st.st_dev, st.st_ino

def _remove_what_failed(base, name, before):
	"""After a failed copy to name in base (_at), whose _copy_state was before: what the copy made there goes. What was there
	before stays, whatever cp wrote through it: a FIFO or device the operator named is theirs."""
	if _copy_state(base, name) not in (None, before):
		try:
			os.remove(*_at(base, name), **_fd_of(base))
		except OSError:
			pass  # its directory will not let it go (0555, sticky, a bind mount): the copy's own error is the one to report

# A landing opened to be read (the skip check): never through a link put there. Not O_NONBLOCK, as 9.87's plain open: the open
# waits for a write lease on the landing to be given up (Samba's kernel oplocks, an NFS server's write delegation), which with the
# flag failed with EAGAIN and ended the run 191; a FIFO put there since the look is waited on too, where with the flag its read
# failed ("not seekable", 191).
_LANDING_READ_FLAGS = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)

def _known_identical(src_path, dest_path, src_size, full_hash, src_st=None, dest_st=None, base=None, src_fd=None, read=None):
	"""is_file_identical, where a side that may not be read is not known to be the same: the copy then goes on, and a source
	stops at _can_open, its old copy kept. Only that: any other read error stays a crash, because cp would truncate first.

	Under -co, which carries no times, a regular landing of the source's size is the same when it reads the same to the end
	(_same_contents), whatever its time: the time test never matched there, so every rerun rewrote every file, and the hash
	reads only the last HASH_SIZE bytes, missing a change before them. Under -hs 0 ("file attributes only") it is rewritten.

	base: the door's result for the landing's directory (copy_file's): the landing is read by its name there, never through
	a link put at it since the look (O_NOFOLLOW; one there, or the name gone, is not known to be the same). src_fd: the
	source as copy_file holds it, which is what is read. read: a list that takes the descriptor the landing was read through
	where the two are the same, for _settle_identical, and the caller to close: what is settled is the file that was read."""
	dest_open = src_open = None
	opened = []
	if base is not None:
		name = os.path.basename(dest_path)
		def dest_open():
			opened.append(os.open(name, _LANDING_READ_FLAGS, dir_fd=base) if base.__class__ is int else
				os.open(os.path.join(base, name), _LANDING_READ_FLAGS))
			return io.FileIO(opened[0], closefd=False)
	if src_fd is not None:
		src_open = functools.partial(io.FileIO, _source_io(src_fd)[0])
	same = False
	try:
		if CONTENT_ONLY and HASH_SIZE > 0:
			src_st, dest_st = src_st or os.stat(src_path), dest_st or os.stat(dest_path)
			if stat.S_ISREG(src_st.st_mode) and stat.S_ISREG(dest_st.st_mode):
				same = src_st.st_size == dest_st.st_size and _same_contents(src_path, dest_path, dest_open, src_open)
				return same
		same = is_file_identical(src_path, dest_path, src_size, full_hash, src_st=src_st, dest_st=dest_st, dest_open=dest_open, src_open=src_open)
		return same
	except PermissionError:
		return False
	except OSError as e:
		if dest_open is not None and e.errno in (errno.ELOOP, errno.ENXIO, errno.ENOENT, errno.ESTALE):
			# a link (O_NOFOLLOW) or a socket put at the landing since the look, or the landing gone, or either side replaced by
			# another client of its network filesystem: the copy looks again
			return False
		raise
	finally:
		if opened:
			if same and read is not None:
				read.append(opened.pop())
			else:
				os.close(opened.pop())

# The errors shutil.copystat's xattr copy ignores (3.6 to 3.14, together): a name the destination or the runner cannot have; and
# EOPNOTSUPP, which a filesystem that has no xattrs or ACLs may answer with (Linux's ENOTSUP is the same number; macOS's are 45
# and 102). One set at every xattr and ACL call of the copy and the skip check (the image state's _xattr_digest, Linux only, and
# -co's carry, _co_carry and _carry_over, keep their own). macOS's "no such attribute" (ENOATTR, 93) is what Linux calls ENODATA.
_ENOATTR = getattr(errno, 'ENOATTR', errno.ENODATA)
_XATTR_SKIPPED = frozenset((errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENODATA, errno.EINVAL, errno.EACCES, _ENOATTR))
# A removal also meets a name gone since the listing.
_XATTR_NOT_REMOVED = _XATTR_SKIPPED | {errno.ENOENT}
# How _settle_identical opens an identical landing: O_PATH on Linux with /proc (_PATH_FDS), elsewhere a regular file for reading.
_SETTLE_PATH_FLAGS = getattr(os, 'O_PATH', 0) | _O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0)
_SETTLE_READ_FLAGS = os.O_RDONLY | _O_NOFOLLOW | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_CLOEXEC', 0)

def _settle_identical(src_path, src_st, dest, look, base=None, src_fd=None, read_fd=None, written=False):
	"""Give dest, a landing the skip check found identical to src_path (look: its lstat then; src_st: the source's, taken before
	the check read it), what the skip has always given it (9.86's _remove_stale_xattrs, copystat, _chown_like_cp, chmod and
	utime): stale portable xattrs removed and the source's set, owner and group as cp -a keeps them, the mode less set-user-ID
	or set-group-ID where the owner or group is not kept, the times where the modification time differs (a read time alone
	is left: reads move it), BSD flags last. Each only where it differs, all through one descriptor checked against the
	look. False, with nothing set, when dest is no longer the file looked at (a link, or another file's name, put there
	since: neither gets the source's owner or mode), for the caller to look again. None, with nothing set, where a root run
	gives its source's rights to a new file only (_needs_new_file; a file capability dest does not have): the caller copies.
	Another user's file that a root run can give nothing, where a server maps root, stays as it is (True; in a move that raises).
	src_fd: the source as copy_file holds it, whose xattrs these are. written: dest is the file this run has just written
	(_takes_data_only): nothing is asked about whose it was, and what cannot be given to it raises.

	read_fd: the descriptor the skip check read dest through (_known_identical's read), so the file that was read is the one
	settled. Without one (-hs 0, a node): on Linux an O_PATH descriptor, reached by its /proc/self/fd name (as
	_carry_over); elsewhere a regular file opened for reading without following a link, and a node by its name in base, its
	owner, times and (where chmod can be told so) mode set relative to base without following a link put at it, its xattrs
	(Linux without /proc; none on macOS) and BSD flags (macOS) by name (no dir_fd form). A FIFO is never opened for reading:
	that lets in a writer blocked on it, and what it writes is lost (on macOS even an O_EVTONLY open does, 9.94 final
	review). base: the door's result for dest's directory (None: its path), which the landing is opened in."""
	base = os.path.dirname(dest) if base is None else base
	leaf = os.path.basename(dest)
	fd = read_fd
	try:
		if fd is None and (_PATH_FDS or stat.S_ISREG(look.st_mode)):
			how = _SETTLE_PATH_FLAGS if _PATH_FDS else _SETTLE_READ_FLAGS
			fd = os.open(leaf, how, dir_fd=base) if base.__class__ is int else os.open(os.path.join(base, leaf), how)
	except OSError as e:
		if e.errno in (errno.ENOENT, errno.ELOOP):
			return False  # gone, or a link put there (O_NOFOLLOW)
		raise
	try:
		now = os.fstat(fd) if fd is not None else os.lstat(*_at(base, leaf), **_fd_of(base))
		if (now.st_dev, now.st_ino, stat.S_IFMT(now.st_mode)) != (look.st_dev, look.st_ino, stat.S_IFMT(look.st_mode)):
			return False
		if fd is None:
			# a node, by its name in base: calls with a dir_fd form never follow a link put at it; xattrs have none
			path, how = _at(base, leaf)[0], dict(_fd_of(base), follow_symlinks=False)
			xpath, xhow = _io(base, leaf, dest), {'follow_symlinks': False}
		else:
			path, how = '/proc/self/fd/%d' % fd if _PATH_FDS and read_fd is None else fd, {}  # the first leads to the descriptor's file, and no further
			xpath, xhow = path, how
		if not written and stat.S_ISREG(now.st_mode) and _needs_new_file(src_path, src_st, now, base, src_fd, identical=True):
			return None
		src, src_how = _source_io(src_path if src_fd is None else src_fd)
		xattrs = _XATTRS is not None and (fd is not None or _XATTRS[0] is not _mac_listxattr)
		if xattrs:
			listxattr, getxattr, setxattr, removexattr = _XATTRS
			try:
				src_names = listxattr(src, **src_how)
			except OSError as e:
				if e.errno not in _XATTR_SKIPPED:
					raise
				src_names = None
			if not written and src_names and 'security.capability' in src_names and os.geteuid() == 0:
				try:
					if getxattr(xpath, 'security.capability', **xhow) != getxattr(src, 'security.capability', **src_how):
						return None
				except OSError as e:
					if e.errno == errno.ENODATA:
						return None  # (any other: a filesystem that keeps none)
		owner_kept = group_kept = True
		chowned = os.name == 'posix' and (now.st_uid, now.st_gid) != (src_st.st_uid, src_st.st_gid)
		if chowned:
			owner_kept, group_kept = _chown_like_cp(path, src_st, base, **how)
		# xattrs after the owner, as cp -a: a chown clears a file capability (security.capability), and before the mode, which
		# may make the file read-only. None to a node on macOS: no xattr call there takes a dir_fd, so they would go by the
		# landing's full path, which a directory on the way swapped for a link leads elsewhere (9.89 carried none there; 9.93).
		if xattrs:
			dest_names = ()  # (a source whose names cannot be listed gives none and takes none away)
			try:
				if src_names is not None:
					dest_names = listxattr(xpath, **xhow)
				src_names = src_names or ()
			except OSError as e:
				if e.errno not in _XATTR_SKIPPED:
					raise
				src_names = dest_names = ()
			for name in dest_names:
				if name not in src_names and _is_portable_xattr(name):
					try:
						removexattr(xpath, name, **xhow)
					except OSError as e:
						if e.errno not in _XATTR_NOT_REMOVED:
							raise
			for name in src_names:
				try:
					value = getxattr(src, name, **src_how)
					if name not in dest_names or getxattr(xpath, name, **xhow) != value:
						setxattr(xpath, name, value, **xhow)
				except OSError as e:
					if e.errno not in _XATTR_SKIPPED:
						raise
			if fd is not None and _XATTRS[0] is _mac_listxattr:
				# macOS's ACL is no listed xattr: by its own calls, through the descriptor checked against the look
				try:
					_mac_sync_acl(src_path, fd)
				except OSError as e:
					if e.errno not in _XATTR_SKIPPED:
						raise
		# As cp -a: no set-user-ID / set-group-ID bit for an owner / group not kept. A chown may have cleared them: set again.
		mode = stat.S_IMODE(src_st.st_mode) & ~((0 if owner_kept else stat.S_ISUID) | (0 if group_kept else stat.S_ISGID))
		if chowned or stat.S_IMODE(now.st_mode) != mode:
			# a node by its name in base: not through a link put at it where chmod can say so (macOS's lchmod; Linux has none,
			# so there, without /proc, the mode follows one)
			_chmod(path, mode, **(how if os.chmod in os.supports_follow_symlinks else _fd_of(base) if fd is None else {}))
		if now.st_mtime_ns != src_st.st_mtime_ns:
			# The read time goes with it, as cp -a gives it; alone it is not chased: a read moves it (relatime moves one older
			# than the change time, which setting it makes it), so the skip check's own read would have it set on every rerun.
			os.utime(path, ns=(src_st.st_atime_ns, src_st.st_mtime_ns), **how)
		if hasattr(os, 'chflags') and _flags_to_set(src_st.st_flags, now.st_flags) != now.st_flags:
			try:
				if fd is not None and _libc() is not None:
					_fchflags(fd, _flags_to_set(src_st.st_flags, now.st_flags))  # the descriptor checked against the look
				else:
					os.chflags(_io(base, leaf, dest), _flags_to_set(src_st.st_flags, now.st_flags), follow_symlinks=False)
			except OSError as e:
				if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
					raise
		return True
	except PermissionError:
		# (A move fails here, as before 10.06: its source would go, and the one copy left be a file that somebody else can change or remove.)
		if written or SYNC_COPIES or os.name != 'posix' or os.geteuid() != 0 or _keeps_owner(base, look.st_dev, src_st.st_uid, src_st.st_gid):
			raise
		return True
	finally:
		if fd is not None and read_fd is None:
			os.close(fd)

def _settle_content_names(src_path, dest, look, base=None):
	"""-co on macOS (_mac_co): give dest, a regular landing the skip check found identical to src_path (look: its lstat then),
	the source's names that belong to the content (_mac_content_xattrs), as a copy of the data gives them: 9.98 gave them only
	there, so a rerun skipped a source whose resource fork or quarantine mark alone had changed. The names are compared by
	path first (two listings a file, and a read of each such name's value on both sides, beside the skip check's read of both
	files' data); only where one differs is dest opened in base (the door's result for its directory, None: its path) without
	following a link, checked against the look, and given them through that descriptor; a name that cannot be given raises, as
	in a copy. False, with nothing set, where dest is no longer the file looked at, for the caller to look again. None, with
	nothing set, where they differ and dest has other names (st_nlink above 1 on the descriptor): they would be given to those
	names too, and -co writes through none (its help), so the caller copies, which puts a new file beside it, as for a change
	of the data. True at once elsewhere (Linux keeps no xattr with the content) and for a node."""
	if not (_mac_co() and stat.S_ISREG(look.st_mode)):
		return True
	def content(path):
		try:
			names = _mac_listxattr(path, follow_symlinks=False)
		except OSError as e:
			if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
				raise
			return {}  # a filesystem without xattrs: none, as _mac_content_xattrs takes it
		return {name: _mac_getxattr(path, name, follow_symlinks=False) for name in names if _mac_xattr_kind(name) == 'c'}
	try:
		if content(src_path) == content(dest):
			return True
	except OSError:
		pass  # asked again through the descriptor, which says what fails
	base = os.path.dirname(dest) if base is None else base
	leaf = os.path.basename(dest)
	try:
		fd = os.open(leaf, _SETTLE_READ_FLAGS, dir_fd=base) if base.__class__ is int else os.open(os.path.join(base, leaf), _SETTLE_READ_FLAGS)
	except OSError as e:
		if e.errno in (errno.ENOENT, errno.ELOOP):
			return False  # gone, or a link put there (O_NOFOLLOW)
		raise
	try:
		now = os.fstat(fd)
		if (now.st_dev, now.st_ino, stat.S_IFMT(now.st_mode)) != (look.st_dev, look.st_ino, stat.S_IFMT(look.st_mode)):
			return False
		if now.st_nlink > 1:
			return None
		# macOS sets and removes an xattr only with write permission, through a descriptor too: the runner's own read-only file
		# (0444, a read-only source's copy) has owner write for the step, as a new file beside has (_cp_made).
		mode = stat.S_IMODE(now.st_mode)
		narrow = now.st_uid == os.geteuid() != 0 and not mode & stat.S_IWUSR
		if narrow:
			os.fchmod(fd, mode | stat.S_IWUSR)
		try:
			_mac_content_xattrs(src_path, fd)
		finally:
			if narrow:
				os.fchmod(fd, mode)
		return True
	finally:
		os.close(fd)

class _CopyFailure(str):
	"""A 'Copy failed' error in ERRORS that names its source (.source): the copy's check (_not_held) asks which sources
	failed. It goes back from a worker with the task's errors, as text does."""
	def __new__(cls, text, source):
		error = str.__new__(cls, text)
		error.source = source
		return error
	def __reduce__(self):
		return _CopyFailure, (str(self), self.source)

def _copy_failed(source, text, said=False):
	"""eprint(text), recorded as the failure of source's copy; said: recorded only (a refusal this process printed already:
	_Refused.said)."""
	if said:
		ERRORS.append(_CopyFailure(text, source))
		return
	eprint(text)
	if ERRORS and ERRORS[-1] == text:
		ERRORS[-1] = _CopyFailure(text, source)

def copy_file(src_path, dest_paths, full_hash=False, verbose=False, concurrent_processes=0, listed=None):
	"""
	Copy a file from the source path to the destination path.

	Args:
		src_path (str): The path of the source file.
		dest_paths (list): The list of paths of the destination file.
		full_hash (bool, optional): Whether to perform a full hash comparison to determine if the files are identical. Defaults to False.
		verbose (bool, optional): Whether to print verbose output. Defaults to False.
		concurrent_processes (int, optional): The number of concurrent processes running in parralle. Used to calculate preemptive back-off to next dest threashold. Defaults to 0 ( Do not back-off ).
		listed (tuple, optional): For a file a listing found (_as_listed): it is copied only from the directory it was listed in. Defaults to None (src_path is followed as named).

	Returns:
		tuple: A tuple containing the size of the copied file, the time taken for the copy operation, and a dictionary of symbolic links encountered during the copy.
	"""
	# The door's answer for each landing's directory (_dest_directory): every name below a destination is looked at, made and
	# written relative to it. Lent by the door, and nothing here asks it for another directory below the same destination
	# while one is in use, except with several landings (-d repeated), which may lie below one named destination (one -d inside
	# another): the call for one closes the other's levels and their numbers are reused. There each is a dup (_kept), kept in
	# owned and closed here whatever happens, as is the source's descriptor (owned[None]).
	# A source that another client of its network filesystem has replaced since the look is looked at again: NFS goes on giving
	# the old file for as long as it caches the lookup (acdirmax, 60 s by default), and only its open meets ESTALE. 3 times,
	# the door's and the landing's bound for such a race.
	for again in (True, True, False):
		bases, owned = {}, {}
		try:
			done = _copy_file(src_path, dest_paths, full_hash, verbose, concurrent_processes, bases, owned, listed, again)
		finally:
			if owned:
				_close_bases(owned)
		if done is not None:
			return done

def _look(dest, bases, landing):
	"""copy_file's look at dest (_landing_of; landing: its _landing_path), relative to the door's answer for its directory
	(bases); where the door could not answer (a transient error: kept out of bases) by its path, as 9.87 looked: nothing
	there is only what the door found missing (None)."""
	return _landing_of(dest, bases[dest] if dest in bases else os.path.dirname(landing[0]), landing)

def _copy_file(src_path, dest_paths, full_hash, verbose, concurrent_processes, bases, owned, listed, again):
	"""copy_file's body; bases: {dest: the door's answer for its landing's directory}, filled here; owned: those that are
	dups (_kept), and under None the source's descriptor, closed by copy_file. again: copy_file calls anew on None, given for
	a source that is gone by the time it is opened, here or by cp, whose part is taken away as any failed copy's."""
	global RANDOM_DESTINATION_SELECTION
	global NO_CREATE_DIR
	global CONTENT_ONLY
	symLinks = {}
	#task_to_run = []
	inDests = dest_paths
	dest_paths = _validate_paths(src_path, dest_paths)
	if dest_paths is None:
		return 0, 0, symLinks
	start_time = time.monotonic()
	# The source is looked at once (its kind, size, times), and each landing once (_landing_of): what the skip check and the
	# first attempt act on. A later attempt looks again.
	# On Linux with /proc the look is through a descriptor (O_PATH, never through a link: it opens no file for reading and
	# acts on no node), and a regular file is held by it to the end: what the skip check reads and settles, and what cp
	# copies, is the file looked at, whatever is put at its path meanwhile (src_fd; None elsewhere: by its path). What cannot be
	# looked at, and a directory (which no caller names: one put at a listed file's path), is no file to copy: cp is not asked,
	# which would copy whatever is at the path when it starts, a directory whole. Nor is what stands at a listed file's path in
	# another directory than it was listed in (_as_listed: asked before the skip check, which settles a landing too), or is a
	# node by now. Without a descriptor to be had (EMFILE, ENFILE) it is taken by its path, as a named one.
	src_fd = None
	try:
		if _PATH_FDS:
			try:
				owned[None] = os.open(src_path, _CARRY_PATH_FLAGS)
				src_st = os.fstat(owned[None])
				if stat.S_ISREG(src_st.st_mode):
					src_fd = owned[None]
			except OSError as e:
				if e.errno not in (errno.EMFILE, errno.ENFILE):
					raise
				src_st = os.lstat(src_path)  # no descriptor to be had: by its path
		else:
			src_st = os.lstat(src_path)
		lost = 'it is a directory now' if stat.S_ISDIR(src_st.st_mode) else None
		if listed and not lost and (not (stat.S_ISREG(src_st.st_mode) or stat.S_ISLNK(src_st.st_mode)) or
				None in owned and not _as_listed(owned[None], src_st, listed)):
			lost = 'it, or a directory on its way, was replaced since it was listed'
	except OSError as e:
		lost = _why(e)
	if lost:
		_copy_failed(src_path, f'Copy failed: cannot copy {src_path} ({lost}), leaving {dest_paths} as they are')
		return 0, time.monotonic() - start_time, symLinks
	src_is_link = stat.S_ISLNK(src_st.st_mode)
	# Each destination's directories go through the door first (_dest_directory, nothing made: the file lands on one of
	# them), so a link there is replaced before anything looks below it, and what follows (the look, the skip check and its
	# metadata, the node probe, the copy) goes relative to the directory it holds (bases). A destination the door refuses is
	# left out, its refusal kept; one whose directory is missing (None) is made by the door at the copy (_cp_once).
	refused = {}
	# Each landing's path (_landing_path) once: the door's directory, the look and the copy act on it.
	landings = {dest: _landing_path(dest) for dest in dest_paths}
	# The door's call for one landing may close another's levels where both lie below one named destination: one -d inside
	# another (_nested_named, once a run), or a landing that is a named destination itself (a -d link to a file is followed at
	# the copy, to wherever it leads then, maybe below another -d). Only there is each answer a dup.
	keep = len(landings) > 1 and (_nested_named() or any(named for _, named in landings.values()))
	for dest in dest_paths:
		if dest in bases or dest in refused:
			continue  # a destination given twice (-d out -d out) is asked once: a second answer would replace the first, never closed
		try:
			base = _dest_directory(os.path.dirname(landings[dest][0]), make=False, source_file=src_path)
			if keep and base.__class__ is int:
				base = owned[dest] = os.dup(base)
			bases[dest] = base
		except _Refused as e:
			refused[dest] = e
		except OSError:
			pass  # _cp_once meets it again, as the copy's error
	if refused:
		dest_paths = [dest for dest in dest_paths if dest not in refused]
		if not dest_paths:
			for refusal in refused.values():
				_copy_failed(src_path, refusal.text(src_path), refusal.said)
			return 0, time.monotonic() - start_time, symLinks
		for refusal in refused.values():
			# Another destination takes the file, so this is no failure; a pinned destination that leads elsewhere now is said
			# once a process, as a note (9.89 said nothing), where no directory sync reached its directory first: the door's
			# first answer is the one that is not said yet, the later ones are (_dest_directory), as is one this process printed
			# already. A directory source's pin refusal is its directory sync's own 213 line (said, so no file prints the Note;
			# 9.89 does the same), and a link's is its own (_say_refused). An -ncd refusal has a note only under -nds,
			# which has no directory sync to say it: once a process for each directory (its key, _NOTED), where 9.89 to 9.93 said
			# nothing. Any other refusal here was said by the directory sync too. A pool worker's note goes to the parent with
			# its task's lines, which prints each note once a run (_line; 9.94 to 9.96: once for each worker that met it).
			if refusal.note is not None and not refusal.said and refusal.key not in _NOTED:
				if refusal.key is not None:
					_NOTED.add(refusal.key)
				_line('Note: ' + refusal.note + '\n', sys.stdout, note=True)
	looks = {dest: _look(dest, bases, landings[dest]) for dest in dest_paths}
	if not src_is_link:
		# cp would put the file inside a directory at its place (dest/x/x), and a move would then lose the source. A link there
		# is a name of the tree, replaced, unless the operator named it (_landing_of).
		usable = [dest for dest in dest_paths if not (looks[dest][1] is not None and stat.S_ISDIR(looks[dest][1].st_mode))]
		if not usable:
			eprint(f'Destination clash: {dest_paths[0]} is a directory, not copying {src_path} over it')
			return 0, 0, symLinks
		dest_paths = usable
	try:
		src_size = _allocated_size(src_st)
		copiedSize = 0
		src_kind = stat.S_IFMT(src_st.st_mode)
		for dest in dest_paths:
			base = bases.get(dest)
			# A landing that changed between the skip check's look and its settling is looked at and judged again, as the door
			# bounds its own race.
			for _ in range(3):
				target, dest_st, _ = looks[dest]
				# Only a regular file, or a node of the source's own kind, can be the same: a link is never identical, and its
				# target's mode and owner are never touched.
				if src_is_link or dest_st is None or not (stat.S_ISREG(dest_st.st_mode) or
						(not stat.S_ISDIR(dest_st.st_mode) and stat.S_IFMT(dest_st.st_mode) == src_kind)):
					break
				read = None if CONTENT_ONLY else []
				if not _known_identical(src_path, target, src_st.st_size, full_hash, src_st=src_st, dest_st=dest_st, base=base, src_fd=src_fd, read=read):
					break
				try:
					settled = (_settle_content_names(src_path, target, dest_st, base) if CONTENT_ONLY else
						_settle_identical(src_path, src_st, target, dest_st, base, src_fd, read[0] if read else None))
				except OSError as e:
					if again and e.errno == errno.ESTALE:
						return None  # the source is gone from its server since the check read it: looked at again
					# Identical, but what the skip gives it cannot be set (a read-only mount, another user's file): a failed
					# copy that names the landing. Under -co only the source's names of the content are given (no owner, mode or
					# time), and the text is the copy route's (_cp_held).
					_copy_failed(src_path, f'Copy failed: ERROR copying {src_path} to {target}: it holds the source\'s ' + (
						f'data, but the source\'s xattrs that belong to its content cannot be given to it ({_why(e)})' if CONTENT_ONLY else
						f'content, but its owner, mode, times or xattrs cannot be set ({_why(e)})'))
					return 0, time.monotonic() - start_time, symLinks
				finally:
					if read:
						os.close(read.pop())
				if settled is None:
					break  # replaced by a new file, not written through: the copy takes it beside (_settle_content_names, _needs_new_file)
				if not settled:
					looks[dest] = _look(dest, bases, landings[dest])
					continue
				if SYNC_COPIES:
					# A copy an earlier run left (or a plain copy before this move) may still be in memory.
					try:
						_sync_landing(target, base)
					except _NotOnDisk as e:
						_copy_failed(src_path, f'Copy failed: ERROR copying {src_path} to {target}: {e}')
						return 0, time.monotonic() - start_time, symLinks
				endTime = time.monotonic()
				return 0, endTime - start_time , symLinks #, task_to_run
			else:
				_copy_failed(src_path, f'Copy failed: ERROR copying {src_path} to {target}: it kept changing while it was looked at')
				return 0, time.monotonic() - start_time, symLinks
		bak_dest_paths = dest_paths.copy()
		using_bak_paths = False
		if src_is_link:
			symLinks[src_path] = dest_paths
		else:
			readable = _can_open(src_path if src_fd is None else _source_io(src_fd)[0], src_st)
			if readable is None and again:
				return None
			if readable is False:
				# No cp at all: cp -a takes away a destination with other names before it finds it cannot read.
				_copy_failed(src_path, f'Copy failed: cannot open {src_path}, leaving {dest_paths} as they are')
				return 0, time.monotonic() - start_time, symLinks
			if not _can_make_node(src_path, dest_paths, src_st, bases, landings):
				_copy_failed(src_path, f'Copy failed: cannot make a device node like {src_path} here, leaving {dest_paths} as they are')
				return 0, time.monotonic() - start_time, symLinks
			copied = False
			copy_error_start = len(ERRORS)
			cp_flags = _cp_flags(src_path, src_st)
			# Why each destination failed, the last attempt's (the door's refusals first).
			failures = dict(refused)
			while (not copied) and dest_paths:
				if RANDOM_DESTINATION_SELECTION:
					idx = random.randrange(len(dest_paths))
				else:
					idx = 0
				dest_path = dest_paths.pop(idx)
				dest_free_space = get_free_space_bytes(os.path.dirname(dest_path))
				if not using_bak_paths:
					to_skip = False
					if dest_free_space < src_size:
						if verbose:
							print(f'\nEstimation: not enough space on {dest_path} to copy {src_path}')
							print(f'Free space: {format_bytes(dest_free_space)}B, Required: {format_bytes(src_size)}B')
						to_skip = True
					if not to_skip and concurrent_processes > 0:
						estimated_concurrent_write_size = max(src_size * log(concurrent_processes),1)
						backoff_threashold = dest_free_space / estimated_concurrent_write_size
						if backoff_threashold < random.random():
							if verbose:
								print(f'\nPreemptively backing off on {dest_path} to copy {src_path} with chance {1- backoff_threashold:.2f}')
								print(f'Estimated concurrent write size: {format_bytes(estimated_concurrent_write_size)}B, Free space: {format_bytes(dest_free_space)}B')
							to_skip = True
						elif verbose:
							print(f'\nLottery Win. Continuing on {dest_path} to copy {src_path} with chance {backoff_threashold:.2f}')
							print(f'Estimated concurrent write size: {format_bytes(estimated_concurrent_write_size)}B, Free space: {format_bytes(dest_free_space)}B')
					if to_skip:
						if not dest_paths:
							using_bak_paths = True
							dest_paths = bak_dest_paths
							if verbose:
								print(f'Pre Gracious copy pass failed. Force trying all destination paths for {src_path}')
						continue
				if verbose:
					print(f'\nTrying to copy from {src_path} to {dest_path}')
				# The forced pass tries once more without --sparse. Its attempts may run short of room: the warning (_space_warning)
				# comes before cp, and cp still tries, as GNU cp does.
				space = (dest_free_space, src_size) if dest_free_space < src_size else None
				for sparse in [True] + ([False] if using_bak_paths else []):
					try:
						if os.name == 'posix':
							if bases.get(dest_path) is None:
								# Missing at the look: judged as the look is (a dangling link the operator named makes no directory),
								# then the door makes it (not under -ncd) and holds it for the copy (one door call a landing otherwise).
								_judge_landing(dest_path, *(looks.get(dest_path) or _landing_of(dest_path, None, landings[dest_path])))
								base = _dest_directory(os.path.dirname(landings[dest_path][0]), make=not NO_CREATE_DIR, source_file=src_path)
								if keep and base.__class__ is int:
									base = owned[dest_path] = os.dup(base)
								bases[dest_path] = base
							# The first attempt at a destination acts on its look; a later one looks again.
							copiedSize = _cp_once(src_path, dest_path, cp_flags, sparse, space, look=looks.pop(dest_path, None), src_st=src_st,
								base=bases[dest_path], landing=landings[dest_path], src_fd=src_fd)
						elif CONTENT_ONLY:
							shutil.copy(src_path, dest_path, follow_symlinks=False)
						else:
							shutil.copy2(src_path, dest_path, follow_symlinks=False)
						if SYNC_COPIES:
							_sync_landing(dest_path, bases.get(dest_path))
						copied = True
						break
					except _Refused as e:
						# What is there will not be written, by any attempt.
						failures[dest_path] = e
						break
					except _WrittenThrough as e:
						failures[dest_path] = e
						for paths in (dest_paths, bak_dest_paths):
							paths[:] = [path for path in paths if path != dest_path]
						break
					except Exception as e:
						if not (isinstance(e, _KeptOld) and dest_path in failures):  # (what an attempt has written is not as it was)
							failures[dest_path] = e
						if again and src_fd is not None and _can_open(_source_io(src_fd)[0], src_st) is None:
							# gone from its server since it was opened above: looked at again, and this attempt's errors go
							ERRORS[copy_error_start:] = [error for error in ERRORS[copy_error_start:] if error.startswith('Space warning:')]
							return None
						if os.name != 'posix':
							break
						if sparse and using_bak_paths and not dest_paths and not verbose:
							_line(f'Error copying {src_path} to {dest_path}, {e}\n', sys.stdout)
							_line(f'Trying to copy from {src_path} to {dest_path} without sparse\n', sys.stdout)
						elif verbose:
							print(f'Error copying {src_path} to {dest_path}, {e}')
				if copied:
					break
				if not dest_paths and (using_bak_paths or not bak_dest_paths):
					for failure in failures.values():
						if isinstance(failure, _Refused):
							_copy_failed(src_path, failure.text(src_path), failure.said)
					last = failures[dest_path]
					if isinstance(last, _KeptOld):
						_copy_failed(src_path, f'Copy failed: cannot copy {src_path} to {dest_path}, leaving {dest_path} as it is: {last}')
					elif not isinstance(last, _Refused):
						_copy_failed(src_path, f'Copy failed: ERROR copying {src_path} to {dest_path}, No more destination paths to try: {last}')
					return 0, time.monotonic() - start_time, symLinks
				elif verbose:
					print(f'Retrying with a different destination path in {dest_paths}')
				if not copied and not using_bak_paths and not dest_paths:
					if verbose:
						print(f'Gracious copy pass failed. Force trying all destination paths for {src_path}')
					using_bak_paths = True
					dest_paths = bak_dest_paths
			if not copied:
				_copy_failed(src_path, f'Copy failed: FAILED to copy {src_path} to {dest_paths}')
				return 0, time.monotonic() - start_time, symLinks
			# A successful retry resolves this file's failed attempts; a space warning stays (it is repeated at the run's end).
			# Preserve errors from earlier files and from path validation above.
			ERRORS[copy_error_start:] = [error for error in ERRORS[copy_error_start:] if error.startswith('Space warning:')]
			if verbose:
				print(f'Copied {src_path} to {dest_path}')
				print(f'Estimated remaining size: {format_bytes(dest_free_space - copiedSize)}B')
	except Exception as e:
		# recorded as this source's failure (_CopyFailure): the copy check then leaves it out, as it does a failed copy
		_copy_failed(src_path, f'Copy process crashed: Fatal Error copying {src_path} to {inDests}: {e}')
		if verbose or not isinstance(e, OSError):
			# a file that cannot be read or reached says so in one line; anything else is a bug and keeps its traceback
			import traceback
			_line(traceback.format_exc() + '\n', sys.stdout)
		return 0, time.monotonic() - start_time, symLinks #, task_to_run
	if not copiedSize:
		copiedSize = src_size
	endTime = time.monotonic()
	return copiedSize, endTime - start_time , symLinks #, task_to_run

def copy_files_bulk(src_files, dst_files,src_path, full_hash=False, verbose=False, concurrent_processes=0):
	"""
	Copy multiple files from source to destination.

	Args:
		src_files (list): List of source file paths.
		dst_files (list): List of original destination file paths.
		src_path (str): Source directory path.
		full_hash (bool, optional): Whether to calculate full hash of files. Defaults to False.
		verbose (bool, optional): Whether to display verbose output. Defaults to False.
		concurrent_processes (int, optional): Number of concurrent processes to pass to copy_file. Defaults to 0.

	Returns:
		tuple: A tuple containing the total size of copied files, total time taken for copying, and a dictionary of symbolic links.

	"""
	total_size = 0
	total_time = 0
	symLinks = {}
	# tasks_to_run = []
	for src in src_files:
		source_relative_path = os.path.relpath(src, src_path)
		dests = [os.path.join(dest_path, source_relative_path) for dest_path in dst_files]
		size , cpTime , rtnSymLinks = copy_file(src, dests, full_hash, verbose,concurrent_processes)
		total_size += size
		total_time += cpTime
		symLinks.update(rtnSymLinks)
	return total_size , total_time, symLinks

def copy_files_bulk_batch(current_jobs, full_hash=False, verbose=False, concurrent_processes=0):
	total_size = 0
	total_time = 0
	symLinks = {}
	# tasks_to_run = []
	for (src_path, dest_paths, f, root) in current_jobs:
		source_relative_path = os.path.relpath(f, src_path)
		if source_relative_path == '.':
			dests = dest_paths
		else:
			dests = [os.path.join(dest_path, source_relative_path) for dest_path in dest_paths]
		size , cpTime , rtnSymLinks = copy_file(f, dests, full_hash, verbose,concurrent_processes, listed=root and root + (source_relative_path,))
		total_size += size
		total_time += cpTime
		symLinks.update(rtnSymLinks)
	return total_size , total_time, symLinks

def copy_file_list_parallel(file_list, links, src_path, dest_paths, max_workers, full_hash=False, verbose=False, files_per_job=1,estimated_size = 0):
	"""
	Copy a list of files in parallel using multiple workers.

	Args:
		file_list (list): List of file paths to be copied.
		links (list): List of symbolic links to be created.
		src_path (str): Source directory path.
		dest_paths (list): Destination directory path lists.
		max_workers (int): Maximum number of worker processes to use.
		full_hash (bool, optional): Whether to perform full file hash comparison. Defaults to False.
		verbose (bool, optional): Whether to print verbose output. Defaults to False.
		files_per_job (int, optional): Number of files to be copied per job. Defaults to 1.

	Returns:
		tuple: A tuple containing the following information:
			- copy_counter (int): Total number of files copied.
			- copy_size_counter (int): Total size of files copied in bytes.
			- symLinks (dict): Dictionary mapping symbolic links to their destination paths.
			- file_list (frozenset): Frozen set of remaining files to be copied.
	"""
	global FILES_RATE_LIMIT
	global BYTES_RATE_LIMIT
	if FILES_RATE_LIMIT or BYTES_RATE_LIMIT:
		max_scheduled_jobs = max_workers
	else:
		max_scheduled_jobs = max_workers * 1.1
	dest_paths = _validate_paths(src_path, dest_paths)
	if dest_paths is None:
		return 0, 0, {}, frozenset()
	file_list_iterator = iter(_path_order(file_list))
	start_time = time.monotonic()
	lastRefreshTime = start_time
	total_files = len(file_list)
	futures = {}
	files_per_job = max(1,files_per_job)
	symLinks = _link_dests(links, src_path, dest_paths)
	if len(file_list) == 0:
		return 0, 0, symLinks , frozenset()
	print(f"Processing {len(file_list)} files with {max_workers} workers")
	apb = Adaptive_Progress_Bar(total_count=total_files,total_size=estimated_size,last_num_job_for_stats=max(1,max_workers//10),process_word='Copied',suppress_all_output=verbose,bytes_rate_limit=BYTES_RATE_LIMIT,files_rate_limit=FILES_RATE_LIMIT)
	last_transition_time = time.monotonic()
	last_under_limit = True
	with _copy_pool(max_workers) as executor:
		while file_list_iterator or futures:
			# counter = 0
			under_limit = apb.under_rate_limit()
			while file_list_iterator and len(futures) < max_scheduled_jobs and under_limit:
				src_files = []
				try:
					# generate some noise from 0.9 to 1.1 to apply to the files per job to attempt spreading out the job scheduling
					noise = random.uniform(0.9, 1.1)
					for _ in range(max(1,round(files_per_job * noise))):
						src_file = next(file_list_iterator)
						src_files.append(src_file)
					future = _submit_task(executor, copy_files_bulk, src_files, dest_paths,src_path, full_hash, verbose,len(futures))
					futures[future] = src_files
					# counter += 1
				except StopIteration:
					if src_files:
						future = _submit_task(executor, copy_files_bulk, src_files, dest_paths,src_path, full_hash, verbose,len(futures))
						futures[future] = src_files
					file_list_iterator = None

			done = _wait(futures, executor)

			#print('\n',len(done) ,'\t', len(futures))
			if file_list_iterator and len(done) > 1 and len(done) / len(futures) > 0.1:
				if verbose:
					print(f'\nTransfer is fast, doubling files per job to {files_per_job * 2}')
				files_per_job *= 2

			current_iteration_total_run_time = 0
			for future in done:
				src_files = futures.pop(future)
				copied_file_count_this_run = len(src_files)
				cpSize, cpTime, rtnSymLinks = _task_result(future, (0, 0, {}), 'Copy process crashed')
				current_iteration_total_run_time += cpTime
				apb.update(num_files=copied_file_count_this_run,cpSize=cpSize,cpTime=cpTime,files_per_job=files_per_job)
				symLinks.update(rtnSymLinks)
			apb.scheduled_jobs = len(futures)
			apb.print_progress()
			if done:
				if verbose:
						print(f'\nAverage cptime is {current_iteration_total_run_time / len(done):0.2f} for {len(done)} jobs with {copied_file_count_this_run} files each')
				if file_list_iterator and copied_file_count_this_run == round(files_per_job) and time.monotonic() - lastRefreshTime > 1:
					files_per_job //= MAGIC_NUMBER
					if verbose:
						print(f'\nCompletion time is long, changing files per job to {files_per_job}')
				#elif file_list_iterator and copied_file_count_this_run == files_per_job and current_iteration_total_run_time / len(done) < 1:
				elif file_list_iterator and copied_file_count_this_run == round(files_per_job) and time.monotonic() - lastRefreshTime < 0.1:
					files_per_job *= MAGIC_NUMBER
					if verbose:
						print(f'\nCompletion time is short, changing files per job to {files_per_job}')
				if files_per_job < 1:
					files_per_job = 1
			else:
				if verbose:
					print('\nNo job is done yet, sleeping for a while and reducing max scheduled jobs by 1')
				max_scheduled_jobs = max(1, max_scheduled_jobs - 1)
				if not under_limit:
					if verbose:
						print('\nWe had hit the rate limit and no job is running currently, setting files per job to 1')
					files_per_job = 1
				time.sleep(apb.refresh_interval)
			if under_limit != last_under_limit:
				last_transition_time = time.monotonic()
				last_under_limit = under_limit
			elif time.monotonic() - last_transition_time > 1:
				if under_limit:
					max_scheduled_jobs =  min(max_scheduled_jobs * MAGIC_NUMBER, max_workers * 1.2)
					if verbose:
						print(f'\nUnder rate limit for a while, increasing max scheduled jobs to {max_scheduled_jobs}')
				else:
					max_scheduled_jobs = max(1, max_scheduled_jobs / MAGIC_NUMBER)
					if verbose:
						print(f'\nOver rate limit for a while, decreasing max scheduled jobs to {max_scheduled_jobs}')
			lastRefreshTime = time.monotonic()
	endTime = time.monotonic()
	apb.stop()
	_print_operation_summary(apb, endTime - start_time, show_bandwidth=True)
	return apb.item_counter, apb.size_counter , symLinks ,file_list

def get_copy_file_job_iter(jobs):
	"""(src_path, dest_paths, file, src_path's _LISTED_ROOTS entry or None) for each file of each job, a job's files in path
	order (_path_order)."""
	for src_path, dest_paths, file_list in jobs:
		root = _LISTED_ROOTS.get(src_path)
		for f in _path_order(file_list):
			yield (src_path, dest_paths, f, root)

def _path_order(paths):
	"""paths sorted as strings: every directory's subtree is one run (the paths that start with its own and a separator), so a
	worker's consecutive landings share their directories, and the door (_dest_directory) enters each directory of a run
	once. 0.07 s a 100,000 paths on 3.14, on a loaded host (the 9.88 plan: 0.37 s a million), once a source."""
	return sorted(paths)

def copy_file_list_parallel_batch(jobs, max_workers, full_hash=False, verbose=False, files_per_job=1,total_item_count=0,total_size_count=0):
	global FILES_RATE_LIMIT
	global BYTES_RATE_LIMIT
	if FILES_RATE_LIMIT or BYTES_RATE_LIMIT:
		max_scheduled_jobs = max_workers
	else:
		max_scheduled_jobs = max_workers * 1.1
	symLinks = {}
	# src_path, dest_paths, file_list
	job_list_iterator = get_copy_file_job_iter(jobs)
	start_time = time.monotonic()
	lastRefreshTime = start_time
	futures = {}
	files_per_job = max(1,files_per_job)

	print(f"Processing {total_item_count} files with {max_workers} workers")
	apb = Adaptive_Progress_Bar(total_count=total_item_count,total_size=total_size_count,last_num_job_for_stats=max(1,max_workers//10),process_word='Copied',suppress_all_output=verbose,bytes_rate_limit=BYTES_RATE_LIMIT,files_rate_limit=FILES_RATE_LIMIT)
	last_transition_time = time.monotonic()
	last_under_limit = True
	with _copy_pool(max_workers) as executor:
		while job_list_iterator or futures:
			# counter = 0
			under_limit = apb.under_rate_limit()
			while job_list_iterator and len(futures) < max_scheduled_jobs and under_limit:
				current_jobs = []
				try:
					# generate some noise from 0.9 to 1.1 to apply to the files per job to attempt spreading out the job scheduling
					noise = random.uniform(0.9, 1.1)
					for _ in range(max(1,round(files_per_job * noise))):
						job = next(job_list_iterator)
						current_jobs.append(job)
					future = _submit_task(executor, copy_files_bulk_batch, current_jobs, full_hash, verbose,len(futures))
					futures[future] = current_jobs
					# counter += 1
				except StopIteration:
					if current_jobs:
						future = _submit_task(executor, copy_files_bulk_batch, current_jobs, full_hash, verbose,len(futures))
						futures[future] = current_jobs
					job_list_iterator = None

			done = _wait(futures, executor)

			#print('\n',len(done) ,'\t', len(futures))
			if job_list_iterator and len(done) > 1 and len(done) / len(futures) > 0.1:
				if verbose:
					print(f'\nTransfer is fast, doubling files per job to {files_per_job * 2}')
				files_per_job *= 2

			current_iteration_total_run_time = 0
			for future in done:
				current_jobs = futures.pop(future)
				copied_file_count_this_run = len(current_jobs)
				cpSize, cpTime, rtnSymLinks = _task_result(future, (0, 0, {}), 'Copy process crashed')
				current_iteration_total_run_time += cpTime
				apb.update(num_files=copied_file_count_this_run,cpSize=cpSize,cpTime=cpTime,files_per_job=files_per_job)
				symLinks.update(rtnSymLinks)
			apb.scheduled_jobs = len(futures)
			apb.print_progress()
			if done:
				if verbose:
						print(f'\nAverage cptime is {current_iteration_total_run_time / len(done):0.2f} for {len(done)} jobs with {copied_file_count_this_run} files each')
				if job_list_iterator and copied_file_count_this_run == round(files_per_job) and time.monotonic() - lastRefreshTime > 1:
					files_per_job //= MAGIC_NUMBER
					if verbose:
						print(f'\nCompletion time is long, changing files per job to {files_per_job}')
				#elif file_list_iterator and copied_file_count_this_run == files_per_job and current_iteration_total_run_time / len(done) < 1:
				elif job_list_iterator and copied_file_count_this_run == round(files_per_job) and time.monotonic() - lastRefreshTime < 0.1:
					files_per_job *= MAGIC_NUMBER
					if verbose:
						print(f'\nCompletion time is short, changing files per job to {files_per_job}')
				if files_per_job < 1:
					files_per_job = 1
			else:
				if verbose:
					print('\nNo job is done yet, sleeping for a while and reducing max scheduled jobs by 1')
				max_scheduled_jobs = max(1, max_scheduled_jobs - 1)
				if not under_limit:
					if verbose:
						print('\nWe had hit the rate limit and no job is running currently, setting files per job to 1')
					files_per_job = 1
				time.sleep(apb.refresh_interval)
			if under_limit != last_under_limit:
				last_transition_time = time.monotonic()
				last_under_limit = under_limit
			elif time.monotonic() - last_transition_time > 1:
				if under_limit:
					max_scheduled_jobs =  min(max_scheduled_jobs * MAGIC_NUMBER, max_workers * 1.2)
					if verbose:
						print(f'\nUnder rate limit for a while, increasing max scheduled jobs to {max_scheduled_jobs}')
				else:
					max_scheduled_jobs = max(1, max_scheduled_jobs / MAGIC_NUMBER)
					if verbose:
						print(f'\nOver rate limit for a while, decreasing max scheduled jobs to {max_scheduled_jobs}')
			lastRefreshTime = time.monotonic()
	endTime = time.monotonic()
	apb.stop()
	_print_operation_summary(apb, endTime - start_time, show_bandwidth=True)
	return apb.item_counter, apb.size_counter , symLinks 

def copy_files_parallel(src_path, dest_paths, max_workers, full_hash=False, verbose=False,files_per_job=1,parallel_file_listing=False,exclude=None):
	dest_paths = _validate_paths(src_path, dest_paths)
	if dest_paths is None:
		return 0, 0, set(), frozenset()
	if exclude and is_excluded(src_path,exclude):
		return 0, 0 , set(), frozenset()

	if not os.path.isdir(src_path):
		src_size, _ , symLinks = copy_file(src_path, dest_paths,full_hash=full_hash, verbose=verbose)
		return 1, src_size , symLinks , frozenset([src_path])
	file_list, links, init_size, folders = get_file_list(src_path, max_workers=max_workers, exclude=exclude, parallel_file_listing=parallel_file_listing)
	total_files = len(file_list)
	print(f"Number of files: {total_files}")
	print(f"Number of links: {len(links)}")
	print(f"Number of folders: {len(folders)}")
	print(f"Estimated size: {format_bytes(init_size)}B")
	return copy_file_list_parallel(file_list=file_list,links=links,src_path=src_path, dest_paths=dest_paths, max_workers=max_workers, full_hash=full_hash, verbose=verbose,files_per_job=files_per_job,estimated_size = init_size)

def _space_needed(file_list, src_path, dest_paths, max_workers):
	"""The bytes a copy of file_list (src_path's files) into dest_paths will take, as -enes counts it: one lstat of each source
	and of its landing at the first destination holding one. No landing: the source's allocated size; a regular file of the
	same size whose time agrees (any time under -co): nothing, the copy skips it; one rewritten in place (a regular file with one
	name, not under -wb): what the source takes beyond it; any other landing (a rewrite beside it, under -wb or for a file of
	several names, or not a regular file): the source's allocated size. A source gone since the listing takes nothing."""
	def look(chunk):
		need = 0
		for file in chunk:
			try:
				st = os.lstat(file)
			except OSError:
				continue
			relative = os.path.relpath(file, src_path)
			for dest_path in dest_paths:
				try:
					landing = os.lstat(dest_path if relative == '.' else os.path.join(dest_path, relative))
					break
				except OSError:
					pass
			else:
				need += _allocated_size(st)
				continue
			regular = stat.S_ISREG(landing.st_mode)
			if regular and landing.st_size == st.st_size and (CONTENT_ONLY or _mtimes_agree(st.st_mtime_ns, landing.st_mtime_ns)):
				continue
			if regular and landing.st_nlink == 1 and not WRITE_BESIDE:
				need += max(0, _allocated_size(st) - _allocated_size(landing))
			else:
				need += _allocated_size(st)
		return need
	it = iter(file_list)
	return sum(_looked_at(iter(lambda: list(itertools.islice(it, 1024)), []), look, max_workers))

def _not_enough_space(file_list, src_path, dest_paths, listed_size, max_workers):
	"""-enes: whether to skip src_path, whose copy into dest_paths does not fit their free space. Only where its listed size does
	not fit is what the copy will write counted (_space_needed): a rerun that has little or nothing to copy goes on."""
	free = sum(get_free_space_bytes(dest_path) for dest_path in dest_paths)
	if free >= listed_size:
		return False
	need = _space_needed(file_list, src_path, dest_paths, max_workers)
	if free >= need:
		return False
	eprint(f'Not enough space: free space on {dest_paths} too small, skipping copy {src_path}')
	print(f'Free space: {format_bytes(free)}B, Required: {format_bytes(need)}B')
	return True

def copy_files_parallel_batch(jobs, max_workers, full_hash=False, verbose=False,files_per_job=1,parallel_file_listing=False,exclude=None,
							  exit_not_enough_space=False,dropped=None):
	newJobs = []
	total_symLinks = {}
	total_files = []
	total_item_count = 0
	total_size_count = 0
	total_link_count = 0
	total_folder_count = 0
	for src_path, dest_paths in jobs:
		lost = dropped.get((src_path, tuple(dest_paths))) if dropped else None
		dest_paths = _validate_paths(src_path, dest_paths)
		if dest_paths is None:
			continue
		if exclude and is_excluded(src_path,exclude):
			continue
		file_list , links,init_size,folders  = get_file_list(src_path, max_workers=max_workers,exclude=exclude,parallel_file_listing=parallel_file_listing)
		if lost:
			file_list, links = file_list - lost, links - lost
		if exit_not_enough_space and _not_enough_space(file_list, src_path, dest_paths, init_size, max_workers):
			continue
		newJobs.append((src_path, dest_paths, file_list))
		total_item_count += len(file_list)
		total_size_count += init_size
		total_link_count += len(links)
		total_folder_count += len(folders)
		total_files.extend(file_list)
		total_symLinks.update(_link_dests(links, src_path, dest_paths))

	print(f"Number of files: {total_item_count}")
	print(f"Number of links: {total_link_count}")
	print(f"Number of folders: {total_folder_count}")
	print(f"Estimated size: {format_bytes(total_size_count)}B")
	item_counter, size_counter , symLinks =  copy_file_list_parallel_batch(newJobs, max_workers=max_workers, full_hash=full_hash, verbose=verbose,files_per_job=files_per_job,total_item_count=total_item_count,total_size_count=total_size_count)
	total_symLinks.update(symLinks)
	return item_counter, size_counter , total_symLinks ,frozenset(total_files)

def copy_files_serial(src_path, dest_paths, full_hash=False, verbose=False,exclude=None):
	global FILES_RATE_LIMIT
	global BYTES_RATE_LIMIT
	dest_paths = _validate_paths(src_path, dest_paths)
	if dest_paths is None:
		return 0, 0 , set(), frozenset()
	if exclude and is_excluded(src_path,exclude):
		return 0, 0 , set(), frozenset()
	if not os.path.isdir(src_path):
		src_size, _ , symLinks = copy_file(src_path, dest_paths,full_hash=full_hash, verbose=verbose)
		return 1, src_size , symLinks , frozenset([src_path])
	file_list,links,init_size,_ = get_file_list(src_path,exclude=exclude,parallel_file_listing=False)
	root = _LISTED_ROOTS.get(src_path)
	links = set(links)
	total_files = len(file_list)
	print(f"Number of files: {total_files}")
	start_time = time.monotonic()
	apb = Adaptive_Progress_Bar(total_count=total_files,total_size=init_size,last_num_job_for_stats=1,process_word='Copied',suppress_all_output=verbose,bytes_rate_limit=BYTES_RATE_LIMIT,files_rate_limit=FILES_RATE_LIMIT)
	for file in _path_order(file_list):
		_check_stop()
		srcRelativePath = os.path.relpath(file, src_path)
		size, cpTime ,rtnSymLinks = copy_file(file, [os.path.join(dest_path, srcRelativePath) for dest_path in dest_paths],full_hash = full_hash, verbose=verbose,
			listed=root and root + (srcRelativePath,))
		#update_progress_bar(copy_counter, copy_size_counter, total_files, start_time)
		apb.update(num_files=1,cpSize=size,cpTime=cpTime,files_per_job=1)
		links.update(rtnSymLinks)
		apb.rate_limit()
	symLinks = _link_dests(links, src_path, dest_paths)
	endTime = time.monotonic()
	apb.stop()
	_print_operation_summary(apb, endTime - start_time, show_bandwidth=True)
	return apb.item_counter, apb.size_counter , symLinks , frozenset(file_list)

def _link_dests(links, src_path, dest_paths):
	"""{link: [where it goes in each dest]} for the symlinks a listing of src_path found."""
	return {link: [os.path.join(dest_path, os.path.relpath(link, src_path)) for dest_path in dest_paths] for link in links}

def copy_files_serial_batch(jobs, full_hash=False, verbose=False,exclude=None,exit_not_enough_space=False,dropped=None):
	# skip if src path or dest path is longer than 4096 characters
	global FILES_RATE_LIMIT
	global BYTES_RATE_LIMIT
	newJobs = []
	total_symLinks = {}
	total_files = []
	copied_count = 0
	copied_size = 0
	total_item_count = 0
	total_size_count = 0
	for src_path, dest_paths in jobs:
		lost = dropped.get((src_path, tuple(dest_paths))) if dropped else None
		dest_paths = _validate_paths(src_path, dest_paths)
		if dest_paths is None:
			continue
		if exclude and is_excluded(src_path,exclude):
			continue
		if not os.path.isdir(src_path) or os.path.islink(src_path):
			if lost and src_path in lost:
				continue
			_check_stop()
			src_size, _ , symLinks = copy_file(src_path, dest_paths,full_hash=full_hash, verbose=verbose)
			#return 1, src_size , symLinks , frozenset([src_path])
			copied_count += 1
			copied_size += src_size
			total_item_count += 1
			total_size_count += src_size
			total_symLinks.update(symLinks)
			total_files.append(src_path)
			continue
		file_list,links,init_size,_ = get_file_list(src_path,exclude=exclude,parallel_file_listing=False)
		if lost:
			file_list, links = file_list - lost, links - lost
		if exit_not_enough_space and _not_enough_space(file_list, src_path, dest_paths, init_size, 1):
			continue
		newJobs.append((src_path, dest_paths, file_list, set(links), init_size))
		total_item_count += len(file_list)
		total_size_count += init_size
		total_files.extend(file_list)
	print(f"Number of files: {total_item_count}")
	print(f"Estimated size: {format_bytes(total_size_count)}B")
	if total_item_count == 0:
		# Nothing to copy, but the directories may still hold symlinks to recreate.
		for src_path, dest_paths, _, links, _ in newJobs:
			total_symLinks.update(_link_dests(links, src_path, dest_paths))
		return 0, 0, total_symLinks, frozenset()
	start_time = time.monotonic()
	apb = Adaptive_Progress_Bar(total_count=total_item_count,total_size=total_size_count,last_num_job_for_stats=1,process_word='Copied',suppress_all_output=verbose,bytes_rate_limit=BYTES_RATE_LIMIT,files_rate_limit=FILES_RATE_LIMIT)
	apb.item_counter = copied_count
	apb.size_counter = copied_size
	for src_path, dest_paths, file_list, links, init_size in newJobs:
		root = _LISTED_ROOTS.get(src_path)
		for file in _path_order(file_list):
			_check_stop()
			srcRelativePath = os.path.relpath(file, src_path)
			size, cpTime ,rtnSymLinks = copy_file(file, [os.path.join(dest_path, srcRelativePath) for dest_path in dest_paths],full_hash = full_hash, verbose=verbose,
				listed=root and root + (srcRelativePath,))
			#update_progress_bar(copy_counter, copy_size_counter, total_files, start_time)
			apb.update(num_files=1,cpSize=size,cpTime=cpTime,files_per_job=1)
			links.update(rtnSymLinks)
			apb.rate_limit()
		total_symLinks.update(_link_dests(links, src_path, dest_paths))
	endTime = time.monotonic()
	apb.stop()
	_print_operation_summary(apb, endTime - start_time, show_bandwidth=True)
	return apb.item_counter, apb.size_counter , total_symLinks , frozenset(total_files)

class copy_scheduler:
	def __init__(self, max_workers = multiprocessing.cpu_count(), full_hash=False, verbose=False,files_per_job=1,
			  parallel_file_listing=False,exclude=None, exit_not_enough_space=False, dropped=None):
		self.max_workers = max_workers
		self.full_hash = full_hash
		self.verbose = verbose	
		self.files_per_job = files_per_job
		self.parallel_file_listing = parallel_file_listing
		self.exclude = exclude
		self.dir_sync_job = []
		self.copy_job = []
		#copy_counter, copy_size_counter , rtnSymLinks , file_list 
		self.copy_counter = 0
		self.copy_size_counter = 0
		self.total_sym_links = {}
		self.total_file_list = []
		# The directory sync's records, for the finish (finish_directories)
		self.dir_records = []
		self.exit_not_enough_space = exit_not_enough_space
		# See _settle_destinations.
		self.dropped = dropped
	def add_dir_sync(self, src, dests):
		self.dir_sync_job.append((src, dests))
	def add_copy(self, src, dests):
		self.copy_job.append((src, dests))
	def process(self):
		if self.dir_sync_job:
			start_time = time.monotonic()
			if self.max_workers == 1:
				links, records = sync_directories_serial_batch(self.dir_sync_job,exclude=self.exclude)
			else:
				links, records = sync_directories_parallel_batch(self.dir_sync_job, max_workers=self.max_workers,verbose=self.verbose,exclude=self.exclude,parallel_file_listing=self.parallel_file_listing)
			self.total_sym_links.update(links)
			self.dir_records += records
			endTime = time.monotonic()
			print(f"\nTime taken to sync directory: {endTime-start_time:0.4f} seconds")
			self.dir_sync_job = []
		if self.copy_job:
			global HASH_SIZE
			if HASH_SIZE == 0:
				print("Using file attributes only for skipping")
			elif xxhash_available:
				print("Using xxhash for skipping")
			else:
				print("Using blake2b for skipping")
			if self.max_workers == 1:
				copy_counter, copy_size_counter , rtnSymLinks , file_list = copy_files_serial_batch(self.copy_job, full_hash = self.full_hash,verbose=self.verbose,exclude=self.exclude,exit_not_enough_space=self.exit_not_enough_space,dropped=self.dropped)
				#total_file_list.update(trim_paths(file_list,src))
				#self.total_file_list.update(trim_paths(rtnSymLinks.keys(),src))
			else:
				copy_counter, copy_size_counter , rtnSymLinks , file_list = copy_files_parallel_batch(self.copy_job, max_workers=self.max_workers,full_hash = self.full_hash,verbose=self.verbose,files_per_job=self.files_per_job,parallel_file_listing=self.parallel_file_listing,exclude=self.exclude,exit_not_enough_space=self.exit_not_enough_space,dropped=self.dropped)
				#total_file_list.update(trim_paths(file_list,src))
				#self.total_file_list.update(trim_paths(rtnSymLinks.keys(),src))
			print(f'Total files copied:     {copy_counter}')
			print(f'Total size copied:      {format_bytes(copy_size_counter)}B')
			print(f'Total files discovered: {len(self.total_file_list)}')
			self.copy_counter += copy_counter
			self.copy_size_counter += copy_size_counter
			self.total_sym_links.update(rtnSymLinks)
			self.total_file_list.extend(file_list)
			self.copy_job = []
		return self.total_file_list, self.total_sym_links, self.dir_records
	def clear(self,clear_pending_jobs=False):
		self.copy_counter = 0
		self.copy_size_counter = 0
		self.total_sym_links = {}
		self.total_file_list = []
		self.dir_records = []
		if clear_pending_jobs:
			self.dir_sync_job = []
			self.copy_job = []


#%% ---- Copy Directories ----
def _below(dest, relative):
	"""dest/relative; the directory itself (relative '.') is dest, not 'dest/.', which does not exist when dest is a file."""
	return dest if relative == os.curdir else os.path.join(dest, relative)

def _make_dest_directory(src_path, dest_path):
	"""dest_path as the directory src_path lands on, made if missing, through the one door (_dest_directory): below a
	named destination a link, FIFO or node there is replaced by the directory. Returns the door's answer for it (a
	descriptor the door lends, valid until its next call below the same destination, or its path); None when a file is in
	the way, or what is there cannot be replaced, which is reported."""
	named = _landing_path(dest_path)[1]
	if os.path.lexists(dest_path) and not os.path.isdir(dest_path) and (named or stat.S_ISREG(os.lstat(dest_path).st_mode)):
		# A file (or a link to one the operator named) is no directory's to take: its mode and owner stay, and nothing can be
		# made below it.
		eprint(f'Destination clash: {dest_path} is not a directory, not syncing the directory {src_path} onto it')
		return None
	try:
		return _dest_directory(dest_path, source=src_path)
	except _Refused as e:
		_say_refused(e, f'the directory {src_path}')
		return None
	except FileExistsError as e:
		# What is in the way (the path the error names: dest_path, or a directory on its way, which _makedirs names whole) that
		# the door did not take for a directory: a file, a FIFO or a link to no directory is left to what comes after, which
		# names it (as hpcp() does for a named destination since 9.94); the hint is for a name that cannot be looked at (a dead
		# mount) or is a directory.
		try:
			there = os.lstat(e.filename if isinstance(e.filename, str) and os.path.isabs(e.filename) else dest_path)
		except OSError:
			there = None
		if there is None or stat.S_ISDIR(there.st_mode):
			_line(f"Destination path {dest_path} maybe a mounted dir, known issue with os.path.exists\nContinuing without creating dest folder...\n")
		return dest_path

def _xattr_names(path):
	"""path's xattr names, None where they cannot be asked for (the errors copystat ignores; no xattr calls)."""
	if _XATTRS is None:
		return None
	try:
		return _XATTRS[0](path)
	except OSError as e:
		if e.errno not in _XATTR_SKIPPED:
			raise
		return None

def _group_alone(path, mode):
	"""mode, that of a directory with a POSIX ACL (path), as it is right without the ACL: the group bits of a mode are then the
	ACL's mask, the most its named users and groups get; the group itself gets what the ACL gives it."""
	with contextlib.suppress(OSError, struct.error):
		entries = {tag: perm for tag, perm, _ in struct.iter_unpack('<HHI', os.getxattr(path, 'system.posix_acl_access')[4:])}
		mode &= ~stat.S_IRWXG | entries.get(0x04, 0) << 3  # (0x04: ACL_GROUP_OBJ, linux/posix_acl.h)
	return mode

def _sync_xattrs(src_path, dest, src_names=...):
	"""Give the directory dest src_path's xattrs (src_names: _xattr_names of it, where the caller has them): stale portable
	ones removed (_remove_stale_xattrs' rule), and each of the source's set where dest lacks it or holds another value, so a
	rerun sets none. The errors copystat ignores are ignored (Python 3.14's set: a name the destination's filesystem or the
	runner may not have). Returns whether it tried to change any (an ACL is an xattr, and setting one sets the mode's group
	bits)."""
	if src_names is ...:
		src_names = _xattr_names(src_path)
	if src_names is None:
		return False
	listxattr, getxattr, setxattr, removexattr = _XATTRS
	try:
		dest_names = set(listxattr(dest))
	except OSError as e:
		if e.errno not in _XATTR_SKIPPED:
			raise
		return False
	changed = False
	wanted = set(src_names)
	for name in dest_names:
		if name in wanted or not _is_portable_xattr(name):
			continue
		changed = True
		try:
			removexattr(dest, name)
		except OSError as e:
			if e.errno not in _XATTR_NOT_REMOVED:
				raise
	for name in src_names:
		try:
			value = getxattr(src_path, name)
			if name in dest_names and getxattr(dest, name) == value:
				continue
			changed = True
			setxattr(dest, name, value)
		except OSError as e:
			if e.errno not in _XATTR_SKIPPED:
				raise
	if isinstance(dest, int) and _XATTRS[0] is _mac_listxattr:
		# macOS's ACL is no listed xattr: by its own calls, through the held descriptor
		try:
			changed = _mac_sync_acl(src_path, dest) or changed
		except OSError as e:
			if e.errno not in _XATTR_SKIPPED:
				raise
	return changed

def _held_directory(held, dest_path):
	"""What a call that acts on a directory itself takes for it (os.stat, chmod, chown, the xattr calls): its /proc/self/fd
	entry for a held O_PATH descriptor (Linux with /proc: an O_PATH descriptor takes no fchmod, fchown or flistxattr), the
	descriptor itself for a held read one (macOS, Linux without /proc), else dest_path (held a path: nothing held)."""
	if isinstance(held, int):
		return '/proc/self/fd/%d' % held if _PATH_FDS else held
	return dest_path

def _shown_directory(e, given, dest_path):
	"""e, an OSError of a call made on given (_held_directory: a directory's /proc/self/fd entry, or its descriptor), naming
	dest_path, the directory, where the error names given. Returns e."""
	for attribute in ('filename', 'filename2'):
		name = getattr(e, attribute, None)
		if name is not None and name == given:
			setattr(e, attribute, dest_path)
	return e

def _start_directory(src_path, dest_path, st, held=None):
	"""The directory sync's part of dest_path's metadata (src_path's lstat st): what does not stop the copy writing into it,
	each made only where dest_path differs. Its owner and group (_chown_like_cp), and its mode, plus read, write and search
	for its owner when the runner is not root and owns it (rsync's rule; root needs none, but where a server maps it): a 0555 source directory still
	takes its files. Then its xattrs: an error there (no room for them, say) is said, and the directory has its owner and
	mode all the same, and gets the rest at the finish. A source's POSIX ACL that dest_path does not take leaves the mode
	without the ACL's mask (_group_alone), with a note once a run. Its times and BSD flags, and the exact mode, wait for the
	finish, after what goes in it (finish_directories), as cp -a and rsync set a directory's last. Returns the finish's record: (src_path, dest_path, the
	mode, atime_ns, mtime_ns, BSD flags or None); the mode is None under -co, which sets no directory metadata. held: the
	door's result for dest_path (_make_dest_directory), which every call acts on (_held_directory): never a link put on
	the way since the door walked it."""
	if CONTENT_ONLY:
		return (src_path, dest_path, None, None, None, None)
	directory = _held_directory(held, dest_path)
	looked = held if held.__class__ is int else directory  # a held descriptor's fstat: no walk through /proc/self/fd
	try:
		mode = stat.S_IMODE(st.st_mode)
		now = os.stat(looked)
		current = stat.S_IMODE(now.st_mode)
		runner = os.geteuid() if hasattr(os, 'geteuid') else 0
		opened = current
		names, failed = None, None
		try:
			names = _xattr_names(src_path)
		except OSError as e:
			failed = e
		acl = bool(names) and 'system.posix_acl_access' in names
		if os.name == 'posix':
			if (now.st_uid, now.st_gid) != (st.st_uid, st.st_gid):
				if not runner and ~current & stat.S_IRWXU:
					# A root that its server maps to another user can make nothing in a 0555 directory of its own (a rerun's), what
					# asks about owners (_keeps_owner) neither. Another's is left to what follows.
					with contextlib.suppress(OSError):
						_chmod(directory, current | stat.S_IRWXU)
				owner_kept, group_kept = _chown_like_cp(directory, st, looked)
				# chmod after chown: no set-user-ID / set-group-ID bit for an owner / group not kept (9.86's rule).
				mode &= ~((0 if owner_kept else stat.S_ISUID) | (0 if group_kept else stat.S_ISGID))
				now = os.stat(looked)
				current = stat.S_IMODE(now.st_mode)
			# (A rerun meets the restrictive mode the finish gave it: opened before its xattrs, or its owner may not set them,
			# EACCES, which copystat's rule ignores, and a source's changed xattr would never come.)
			# (What a root run makes where a server maps root is that user's: _OWNERS_GIVEN.)
			owners = stat.S_IRWXU if now.st_uid == (runner or _OWNERS_GIVEN.get(now.st_dev)) else 0
			opened = mode | owners
			if current != opened:
				# Until its source's ACL is on it, the group has what the ACL gives it, not the mask (_group_alone).
				first = _group_alone(src_path, mode) | owners if acl else opened
				if current != first:
					_chmod(directory, first)
		try:
			changed = _sync_xattrs(src_path, directory, names)
		except OSError as e:
			changed, failed = True, e
		if failed is not None:
			eprint(f'Directory sync error: {src_path} to {dest_path}: {_shown_directory(failed, directory, dest_path)}')
		if acl and 'system.posix_acl_access' not in (_xattr_names(directory) or ()):
			mode = _group_alone(src_path, mode)
			opened = mode | owners
			_line('Note: where a destination takes no POSIX ACLs, a directory that has one is copied without it: its group gets '
				'what the ACL gave it, and the users and groups the ACL names get nothing there\n', sys.stdout, note=True)
			changed = True
		if changed and stat.S_IMODE(os.stat(looked).st_mode) != opened:
			_chmod(directory, opened)  # an ACL sets the mode's group bits
		return (src_path, dest_path, mode, st.st_atime_ns, st.st_mtime_ns, getattr(st, 'st_flags', None))
	except OSError as e:
		# the error names the directory by what the call was given (its /proc/self/fd entry, or the descriptor): its path, as 9.87's did
		raise _shown_directory(e, directory, dest_path)

def _sync_directory(src_path, dest_paths):
	"""The directory sync of src_path onto dest_paths: each made (_make_dest_directory) and given its start
	(_start_directory). (count, seconds, {link: dests} for a source that is a link, the finish's records); a source that is
	no directory any more is an error, with no records."""
	start_time = time.monotonic()
	dest_paths = _validate_paths(src_path, dest_paths)
	if dest_paths is None:
		return 0, 0, {}, []
	if os.path.islink(src_path):
		return 0, time.monotonic() - start_time, {src_path: dest_paths}, []
	if not os.path.lexists(src_path):
		# A live tree: the directory went away after it was listed. The destination keeps what it has.
		eprint(f'Directory sync error: {src_path} no longer exists')
		return 1, time.monotonic() - start_time, {}, []
	if not os.path.isdir(src_path):
		# The same, and something else took its place: no file the listing found, so not one to copy.
		eprint(f'Directory sync error: {src_path} is no longer a directory')
		return 1, time.monotonic() - start_time, {}, []
	try:
		st = os.stat(src_path)
	except OSError as e:
		# A live tree: the directory went away (or became unreadable) after it was listed.
		eprint(f'Directory sync error: {src_path}: {e}')
		return 1, time.monotonic() - start_time, {}, []
	records = []
	for dest_path in dest_paths:
		# One directory that cannot be created or synced is recorded; the others (and the other dests) go on. The door's answer
		# is used before the next dest's door call.
		try:
			held = _make_dest_directory(src_path, dest_path)
			if held is not None:
				records.append(_start_directory(src_path, dest_path, st, held))
		except OSError as e:
			eprint(f'Directory sync error: {src_path} to {dest_path}: {e}')
	return 1, time.monotonic() - start_time, {}, records

def sync_directory_metadata(src_path, dest_paths):
	"""src_path's directory onto each of dest_paths, its metadata whole now: the sync and its finish at once, for a directory
	whose contents are in place already (a patch's, an image's parents). (count, seconds, {link: dests})."""
	count, seconds, links, records = _sync_directory(src_path, dest_paths)
	for record in records:
		_finish_directory(record)
	return count, seconds, links

def _first_mode(mode):
	"""The mode the finish gives a directory whose final mode is mode: in a move by a non-root runner, one without owner
	search keeps owner read and search until the move's check and removal are done (_finish_late), or every name below it
	would be out of the runner's reach (its fsyncs, the check's looks: 212 or 213 where the copy was whole)."""
	if mode is not None and SYNC_COPIES and hasattr(os, 'geteuid') and os.geteuid() != 0 and not mode & stat.S_IXUSR:
		return mode | stat.S_IRUSR | stat.S_IXUSR
	return mode

def _synced_at_finish(mode):
	"""Whether the finish fsyncs a directory of this final mode itself (a move): one whose first mode (_first_mode) lets a
	non-root owner not read it, which no later open by the runner reaches (_sync_moved_directories passes it over)."""
	first = _first_mode(mode)
	return first is not None and hasattr(os, 'geteuid') and os.geteuid() != 0 and not first & stat.S_IRUSR

def _finish_late(records):
	"""After a non-root move's removal step (ran, skipped, stopped, or ended by an error): the exact mode of each directory
	_first_mode left open to its owner,
	deepest first (each parent still searchable while its children are set), each fsynced through its own descriptor
	(_finish_directory, late)."""
	late = [record for record in records if record[2] is not None and _first_mode(record[2]) != record[2]]
	for record in sorted(late, key=lambda record: -os.path.abspath(record[1]).count(os.sep)):
		_finish_directory(record, sync=True, late=True)

def _finish_directory(record, sync=False, late=False):
	"""The rest of a synced directory's metadata, once what goes in it is in (_start_directory's record): its exact mode (in a
	non-root move first _first_mode's, and the exact one in the late pass, late: _finish_late), its times and its BSD flags,
	each set only where the directory differs, through one descriptor opened without following a link (a link the operator
	named with -d is followed, as everywhere). sync (a move): a directory its mode shuts to its owner (_synced_at_finish), or
	any in the late pass, is fsynced through that descriptor, opened while the mode still let its owner in; the others are
	fsynced after the whole finish, once each (an fsync right after each change would commit the journal once per
	directory). A failure is a Directory sync error, or the move's copy failure when only the fsync failed. Below a named
	destination the directory is opened by its name in its parent as the door holds it (_dest_directory, nothing made), the
	named destination itself through the door (its pin), so a directory on the way swapped for a link since is not followed;
	BSD flags (macOS) go through that descriptor too (fchflags, by libc through ctypes: Python has none), by name only where
	libc cannot be reached."""
	src_path, dest_path, mode, atime_ns, mtime_ns, flags = record
	if mode is None:
		return  # -co: no directory metadata
	if os.name != 'posix':
		try:
			os.chmod(dest_path, mode)
			os.utime(dest_path, ns=(atime_ns, mtime_ns))
		except OSError as e:
			eprint(f'Directory sync error: {src_path} to {dest_path}: {e}')
		return
	how = os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_DIRECTORY', 0)
	path = os.path.abspath(dest_path)
	base = None
	try:
		if path in NAMED_DESTS:
			# the named destination, followed as named, through the door's open of it
			base, name = _dest_directory(path, make=False), os.curdir
		else:
			how |= _O_NOFOLLOW
			base, name = _dest_directory(os.path.dirname(path), make=False), os.path.basename(path)
		if base is None:
			raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), dest_path)
		fd = os.open(name, how, dir_fd=base) if base.__class__ is int else os.open(os.path.join(base, name), how)
	except _Refused as e:
		_say_refused(e, f'the directory {src_path}')
		return
	except OSError as e:
		eprint(f'Directory sync error: {src_path} to {dest_path}: {_shown(e, os.path.dirname(path), base)}')
		return
	try:
		try:
			now = os.fstat(fd)
			wanted = mode if late else _first_mode(mode)
			if stat.S_IMODE(now.st_mode) != wanted:
				_chmod(fd, wanted, 'fchmod')
			# The read time with the modification time, as cp -a gives both; one that alone differs is left, as a file's
			# (_settle_identical): a read moves it where it is not after the change time, which any set makes now, so a rerun
			# chasing it would set it and move the change time on every run (EL8, relatime: the rerun's own listing did).
			# Within the step the destination keeps (_time_stored_as): vfat keeps 2 s, exFAT 10 ms, HFS+ 1 s, and an exact compare
			# set every directory's times again on each rerun there.
			if not _time_stored_as(now.st_mtime_ns, mtime_ns):
				os.utime(fd if os.utime in os.supports_fd else dest_path, ns=(atime_ns, mtime_ns))
			if flags is not None and hasattr(os, 'chflags'):
				flags = _flags_to_set(flags, now.st_flags)
				if flags != now.st_flags:
					if _libc() is not None:
						_fchflags(fd, flags)  # the descriptor the mode and times went through: a -d link's directory, not the link
					else:
						os.chflags(dest_path, flags, follow_symlinks=False)  # no libc through ctypes: by name, as 9.89
		except OSError as e:
			eprint(f'Directory sync error: {src_path} to {dest_path}: ' + ("its mode, set after the move's removal: " if late else '') + str(e))
		if sync and (late or _synced_at_finish(mode)):
			try:
				os.fsync(fd)
			except OSError as e:
				if e.errno not in _NO_FSYNC:
					eprint(f'Copy failed: the directory {dest_path} cannot be written to disk ({_why(e)})')
	finally:
		os.close(fd)

def _finish_directories_job(records, sync):
	"""A finish job in a pool worker: finish each record (_finish_directory). (count, 0, {})."""
	for record in records:
		_finish_directory(record, sync)
	return len(records), 0, {}

# A finish job's directories: the folder sync's folder_per_job default, for the same per-job overhead. A pass of at most one
# job's directories runs in the parent: a pool would run it in one worker, after a pool start (about 23 ms).
_FINISH_PER_JOB = 64

def finish_directories(records, max_workers, sync=False):
	"""Give each directory the copy synced the rest of its metadata (_finish_directory), deepest first, once what goes in it
	(its files, links, subdirectories and -rme's removals) is in: a directory written into after its times were set keeps the
	write's time, and a 0555 one would refuse its files. One pool for the whole pass, each depth done before the next starts,
	so a child's times are set through its parent while the parent's own mode still lets its owner search it; in the parent
	under -s or for one job's worth. sync (a move, M2): a directory its mode shuts to its owner is fsynced through the
	descriptor that set it (_finish_directory); _sync_moved_directories fsyncs the rest."""
	records = [record for record in records if record[2] is not None]
	if not records:
		return
	by_depth = {}
	for record in records:
		by_depth.setdefault(os.path.abspath(record[1]).count(os.sep), []).append(record)
	depths = sorted(by_depth, reverse=True)
	if max_workers <= 1 or len(records) <= _FINISH_PER_JOB:
		for depth in depths:
			for record in by_depth[depth]:
				_check_stop()
				_finish_directory(record, sync)
		return
	with _pool(max(1, min(max_workers, -(-len(records) // _FINISH_PER_JOB)))) as executor:
		for depth in depths:
			level = by_depth[depth]
			futures = {_submit_task(executor, _finish_directories_job, level[i:i + _FINISH_PER_JOB], sync)
				for i in range(0, len(level), _FINISH_PER_JOB)}
			while futures:
				for future in _wait(futures, executor):
					futures.discard(future)
					_task_result(future, (0, 0, {}), 'Copy process crashed')

def _first_missing(path):
	"""The topmost directory on the way to path (made absolute) that is not there yet, path itself when only it is missing;
	None when path is there. A run makes it, and a name made in a directory is on disk only once that directory is fsynced."""
	path, missing = os.path.abspath(path), None
	while not os.path.lexists(path):
		missing, parent = path, os.path.dirname(path)
		if parent == path:
			break
		path = parent
	return missing

def _sync_moved_directories(files, link_dirs, src_paths, dests, dest_image, records, max_workers, made_tops=()):
	"""A move's directory fsyncs, once the finish (finish_directories) is done: each directory the copy synced (records), but
	those the finish fsynced (_synced_at_finish), the directory of every file landing (files: the copy's source paths, one
	directory map per source directory, so a -nds move is covered), those a link was made in (link_dirs), and the parent of
	each source's landing, and for each directory a -d path made (made_tops, _first_missing) its parent and every directory
	from it down to the destination, once each. fsync(2) promises a new name only with its directory's fsync: on ext4 and XFS a file's
	own fsync commits it, elsewhere not; there the first fsync here commits every change before it, so the rest cost little
	(2,040 directories fsynced each right after its own change took 1.4 to 3.1 s on EL7 and EL8, against 9.86's 0.4 to 0.7 s
	for the move). In max_workers threads: an fsync waits on the disk, not the CPU. A directory that is not there (a -nds landing directory in a destination its files did not go to)
	has nothing to write, and another user's that this run may not read (a write-only drop box) is passed over (_fsync_file).
	A failure is a failed copy: Copy failed: the directory DIR cannot be written to disk (why), and the move removes nothing.
	Returns the directories it fsynced (or tried to)."""
	by_source = _by_source(_src_to_dest_map(src_paths, dests, dest_image))
	directories = set(link_dirs or ())
	directories.update(record[1] for record in records)
	finished = {os.path.abspath(record[1]) for record in records if _synced_at_finish(record[2])}
	for parent in {os.path.dirname(path) for path in files}:
		directories.update(_landings(parent, by_source))
	for _, landings in _src_to_dest_map(src_paths, dests, dest_image):
		directories.update(os.path.dirname(os.path.normpath(landing)) for landing in landings)
	for top in made_tops:
		# its parent holds its name; below it, every directory on the way to a destination it holds (a file destination's
		# own directory up)
		directories.add(os.path.dirname(top))
		for dest in dests:
			path = os.path.abspath(dest)
			if not os.path.isdir(path):
				path = os.path.dirname(path)
			while path == top or path.startswith(top.rstrip(os.sep) + os.sep):
				directories.add(path)
				path = os.path.dirname(path)
	directories = {os.path.abspath(directory) for directory in directories}
	# The directories between a destination and each landing directory: under -nds no folder sync made them records, and a
	# name made in one is promised to disk only by its own fsync. With the folder sync each parent is a record already: one
	# look each.
	roots = [os.path.abspath(dest).rstrip(os.sep) + os.sep for dest in dests]
	for directory in sorted(directories):
		parent = os.path.dirname(directory)
		while parent != directory and parent not in directories and any((parent + os.sep).startswith(root) for root in roots):
			directories.add(parent)
			directory, parent = parent, os.path.dirname(parent)
	# One spelling each; a destination named as a link to a directory is fsynced where it leads (_fsync_file passes a link).
	directories -= finished
	directories = sorted({os.path.realpath(directory) if directory in NAMED_DESTS else directory for directory in directories})
	def sync(directory):
		if _STOPPED_PID is not None:
			return  # stopped (the parent raises it): the rest is left, and the move removes nothing
		try:
			_fsync_file(directory)
		except FileNotFoundError:
			pass
		except OSError as e:
			eprint(f'Copy failed: the directory {directory} cannot be written to disk ({_why(e)})')
	if max_workers <= 1 or len(directories) <= 1:
		for directory in directories:
			sync(directory)
	else:
		with concurrent.futures.ThreadPoolExecutor(min(max_workers, len(directories))) as threads:
			for _ in threads.map(sync, directories):
				pass
	return directories

# fcntl(F_FULLFSYNC)'s errors that say the drive cannot be asked (a filesystem without it, such as SMB or FUSE), not that the
# flush failed
_NO_FULL_FLUSH = frozenset(getattr(errno, name) for name in ('ENOTSUP', 'EOPNOTSUPP', 'EINVAL', 'ENOTTY', 'EBADF') if hasattr(errno, name))

def _flush_drives(files, directories, src_paths, dests, dest_image):
	"""A move's last write before its removal, where fcntl has F_FULLFSYNC (macOS): fsync there returns once the data is in
	the drive's own cache, and F_FULLFSYNC "drains the entire queue of the device and acts as a barrier" (xnu's fcntl(2)), so
	one call per destination filesystem the move wrote to (st_dev; one per filesystem is at least one per device) makes every
	earlier fsync there durable. On one landing file there (SQLite's call), or on a directory the move fsynced (directories)
	where no file landed. A drive that cannot be asked (_NO_FULL_FLUSH) gets a Note and the move goes on, as 9.86 never asked;
	a failed flush is a failed copy (Copy failed: the drive under DIR could not flush its cache), and the move removes nothing."""
	try:
		import fcntl
	except ImportError:
		return
	command = getattr(fcntl, 'F_FULLFSYNC', None)
	if command is None:
		return
	by_source = _by_source(_src_to_dest_map(src_paths, dests, dest_image))
	targets = {}
	seen = set()
	# One landing file per source directory: a directory's files are on its filesystem.
	for path in files:
		parent = os.path.dirname(path)
		if parent in seen:
			continue
		seen.add(parent)
		for landing in _landings(path, by_source):
			with contextlib.suppress(OSError):
				st = os.stat(landing)
				if stat.S_ISREG(st.st_mode):
					targets.setdefault(st.st_dev, landing)
	for directory in sorted(directories):
		with contextlib.suppress(OSError):
			targets.setdefault(os.stat(directory).st_dev, directory)
	for path in targets.values():
		_check_stop()
		where = path if os.path.isdir(path) else os.path.dirname(path)
		try:
			try:
				fd = os.open(path, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
			except PermissionError:
				if where == path:
					raise
				# A landing its owner may not read (a copy of another user's file of mode 0044, which _fsync_file opens by a
				# chmod): its directory is on the same filesystem, and the flush is the whole device's.
				fd = os.open(where, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
			try:
				fcntl.fcntl(fd, command)
			finally:
				os.close(fd)
		except OSError as e:
			# PermissionError: neither that landing nor its directory opens for this run (another user's write-only drop box),
			# so the drive cannot be asked through it, as the approved drop-box entry passes over its fsync.
			if e.errno in _NO_FULL_FLUSH or isinstance(e, PermissionError):
				print(f'Note: the drive under {where} could not be asked to flush its cache ({_why(e)}): a power cut soon after '
					'this move can lose files whose sources are removed', file=sys.stderr)
			else:
				eprint(f'Copy failed: the drive under {where} could not flush its cache ({_why(e)})')

def sync_directory_metadata_bulk(src_paths, dest_paths,src_path):
	"""_sync_directory for each of src_paths (below src_path) onto its place below each of dest_paths: (count, seconds,
	{link: dests}, the finish's records)."""
	total_count = 0
	total_time = 0
	symLinks = {}
	records = []
	for src in src_paths:
		source_relative_path = os.path.relpath(src, src_path)
		dests = [_below(dest_path, source_relative_path) for dest_path in dest_paths]
		count, cpTime, rtnSymLinks, done = _sync_directory(src, dests)
		total_count += count
		total_time += cpTime
		symLinks.update(rtnSymLinks)
		records += done
	return total_count, total_time, symLinks, records

def sync_directory_metadata_bulk_batch(jobs):
	"""sync_directory_metadata_bulk for (src_path, folder, dest_paths) jobs."""
	total_count = 0
	total_time = 0
	symLinks = {}
	records = []
	for (src_path,folder,dest_paths) in jobs:
		source_relative_path = os.path.relpath(folder, src_path)
		dests = [_below(dest_path, source_relative_path) for dest_path in dest_paths]
		count, cpTime, rtnSymLinks, done = _sync_directory(folder, dests)
		total_count += count
		total_time += cpTime
		symLinks.update(rtnSymLinks)
		records += done
	return total_count, total_time, symLinks, records

def _folder_syncs(jobs, list_folders, copy_link_or_file, exclude):
	"""The folder syncs of a batch of (src, dests) jobs: (src, folder, dests) for each job's root, then each folder its listing
	has (list_folders(src); the root among them) in path order (_path_order), in job order, one per destination directory:
	the last, as merged sources' files go (a later source's replaces an earlier one's), so a directory several jobs share is
	synced once, from the later source; and the root once. A job whose src is no directory is handed to
	copy_link_or_file(src, dests), as before; one excluded or with no valid destination is left out. One source shares
	nothing but its root, and is not keyed: a key a folder (made absolute) cost 8 to 28 s per million folders on 3.14 to 3.6,
	in this process, before any sync starts (9.87 0.7 to 1.8 s)."""
	listed = []
	for src, dests in jobs:
		dests = _validate_paths(src, dests)
		if dests is None:
			continue
		if exclude and is_excluded(src, exclude):
			continue
		if not os.path.isdir(src):
			copy_link_or_file(src, dests)
			continue
		listed.append((src, dests, _path_order(list_folders(src))))
	if len(listed) == 1:
		src, dests, folders = listed[0]
		return [(src, src, dests)] + [(src, folder, dests) for folder in folders if folder != src]
	syncs, keys = [], []
	for src, dests, folders in listed:
		# Each destination made absolute once; a folder's place below src from its name (a listing spells each folder as src,
		# as given, with the names below it), relpath only where it does not.
		bases = [os.path.abspath(dest) for dest in dests]
		head = src.rstrip(os.sep) + os.sep
		for folder in itertools.chain((src,), folders):
			below = folder[len(head):].strip(os.sep) if folder.startswith(head) else os.path.relpath(folder, src)
			below = '' if below == os.curdir else below
			syncs.append((src, folder, dests))
			keys.append(tuple(os.path.join(base, below) if below else base for base in bases))
	last = {key: index for index, key in enumerate(keys)}
	return [sync for index, sync in enumerate(syncs) if last[keys[index]] == index]

def sync_directories_parallel_batch(jobs, max_workers, verbose=False,folder_per_job=64,exclude=None,parallel_file_listing=False):
	"""Sync the directories of (src, dests) jobs (a pool of max_workers / 4, at least 2): ({link: dests}, the finish's records).
	A destination directory that several jobs share (merged sources), or a job's root and its listing, is synced once, from
	the last job that has it (_folder_syncs), and gives one record. The roots are synced here first, the rest in the pool."""
	global FILES_RATE_LIMIT
	global BYTES_RATE_LIMIT
	if FILES_RATE_LIMIT or BYTES_RATE_LIMIT:
		max_scheduled_jobs = max_workers
	else:
		max_scheduled_jobs = max_workers * 1.1
	symLinks = {}
	records = []
	def copy_link_or_file(src, dests):
		symLinks.update(copy_file(src, dests)[2])
	syncs = _folder_syncs(jobs, lambda src: get_file_list(src, max_workers=max_workers,exclude=exclude,parallel_file_listing=parallel_file_listing)[3],
		copy_link_or_file, exclude)
	# Destinations are unique: which runs first decides nothing.
	for src, folder, dests in syncs:
		if folder == src:
			records += _sync_directory(src, dests)[3]
	allFolderToSync = [sync for sync in syncs if sync[1] != sync[0]]
	if not allFolderToSync:
		return symLinks, records
	print(f"Syncing Dir for {len(allFolderToSync)} folders with {max_workers} workers")
	apb = Adaptive_Progress_Bar(total_count=len(allFolderToSync),total_size=len(allFolderToSync),suppress_all_output=verbose,process_word='Synced',bytes_rate_limit=BYTES_RATE_LIMIT,files_rate_limit=FILES_RATE_LIMIT)
	job_iterator = iter(allFolderToSync)
	futures = {}
	start_time = time.monotonic()
	last_refresh_time = start_time
	max_workers = max(2,int(max_workers / 4))
	folder_per_job = max(1,folder_per_job)
	num_folders_copied_this_job = 0
	
	with _copy_pool(max_workers) as executor:
		while job_iterator or futures:
			while job_iterator and len(futures) <  max_scheduled_jobs and apb.under_rate_limit():
				currentJobs = []
				try:
					for _ in range(folder_per_job):
						currentJobs.append(next(job_iterator))
					future = _submit_task(executor, sync_directory_metadata_bulk_batch, currentJobs)
					futures[future] = currentJobs
				except StopIteration:
					if currentJobs:
						future = _submit_task(executor, sync_directory_metadata_bulk_batch, currentJobs)
						futures[future] = currentJobs
					job_iterator = None

			done = _wait(futures, executor)
			time_spent_this_iter = 0
			for future in done:
				currentJobs = futures.pop(future)
				num_folders_copied_this_job = len(currentJobs)
				cpSize, cpTime, rtnSymLinks, done_records = _task_result(future, (0, 0, {}, []), 'Copy process crashed')
				time_spent_this_iter += cpTime
				apb.update(num_files=num_folders_copied_this_job, cpSize=cpSize, cpTime=cpTime , files_per_job=folder_per_job)
				symLinks.update(rtnSymLinks)
				records += done_records
			apb.scheduled_jobs = len(futures)
			apb.print_progress()
			if done:
				if verbose:
						print(f'\nAverage cptime is {time_spent_this_iter / len(done):0.2f} for {len(done)} jobs with {num_folders_copied_this_job} folders each')
				if job_iterator and num_folders_copied_this_job == folder_per_job and (time_spent_this_iter / len(done) > 5 or time.monotonic() - last_refresh_time > 5):
					folder_per_job //= MAGIC_NUMBER
					folder_per_job = round(folder_per_job)
					if verbose:
						print(f'\nCompletion time is long, changing folders per job to {folder_per_job}')
				elif job_iterator and num_folders_copied_this_job == folder_per_job and time_spent_this_iter / len(done) < 1:
					folder_per_job *= MAGIC_NUMBER
					folder_per_job = round(folder_per_job)
					if verbose:
						print(f'\nCompletion time is short, changing folders per job to {folder_per_job}')
				if folder_per_job < 1:
					folder_per_job = 1
			else:
				if not apb.under_rate_limit():
					if verbose:
						print('\nWe had hit the rate limit and no job is running currently, setting folders per job to 1')
					folder_per_job = 1
				time.sleep(apb.refresh_interval)
			last_refresh_time = time.monotonic()

	endTime = time.monotonic()
	apb.stop()
	_print_operation_summary(apb, endTime - start_time, unit='folder', show_bandwidth=True)
	return symLinks, records

def sync_directories_serial_batch(jobs,exclude=None):
	"""sync_directories_parallel_batch in this process: ({link: dests}, the finish's records), one sync and one record per
	destination directory (_folder_syncs), in job order."""
	global FILES_RATE_LIMIT
	global BYTES_RATE_LIMIT
	symLinks = {}
	records = []
	def copy_link_or_file(src, dests):
		symLinks.update(copy_file(src, dests)[2])
	syncs = _folder_syncs(jobs, lambda src: get_file_list(src,exclude=exclude,parallel_file_listing=False)[3], copy_link_or_file, exclude)
	if not syncs:
		return symLinks, records
	print(f"Syncing Dir from {len({(src, tuple(dests)) for src, _, dests in syncs})} in single thread")
	apb = Adaptive_Progress_Bar(total_count=len(syncs),total_size=len(syncs),process_word='Synced',bytes_rate_limit=BYTES_RATE_LIMIT,files_rate_limit=FILES_RATE_LIMIT)
	for src, folder, dests in syncs:
		source_relative_path = os.path.relpath(folder, src)
		count, cpTime, _, done = _sync_directory(folder, [_below(dest, source_relative_path) for dest in dests])
		records += done
		apb.update(num_files=1, cpSize=count, cpTime=cpTime , files_per_job=1)
		apb.rate_limit()
	apb.stop()
	return symLinks, records

#%% ---- Compare Files ----
def _compare_file_lists(file_list, file_list2, diff_file_list=None, tar_diff_file_list = False):
	"""Compare two -fl style entry sets (src, dest) and report the rows that turn dest into src."""
	new_entries = _parse_file_list_lines(file_list)
	base_entries = _parse_file_list_lines(file_list2, live_keys=new_entries)
	print('-'*80)
	print(f"Number of files in src: {len(new_entries)}")
	print(f"Number of files in dest: {len(base_entries)}")
	rows = _rows_from_list_entries(new_entries, base_entries)
	report_changes(rows, diff_file_list, tar_diff_file_list)
	return rows

# Preserve the public name while avoiding the boolean option's name in store_file_list.
compare_file_list = _compare_file_lists

#%% ---- Diff Image ----
DIFF_DIR_NAME = '.hpcp_diff'
DIFF_FORMAT_VERSION = 3
# Single-filesystem patches keep the version hpcp 9.65 reads; disk patches (layout disk) are version 2; a patch whose
# states carry the full-hash mark (_FULL_HASH_MARK, FAT files, hpcp 9.69) is version 3, which 9.68 and older refuse.
_SINGLE_FS_FORMAT_VERSION = 1
_DISK_FORMAT_VERSION = 2
_FULL_HASH_FORMAT_VERSION = 3

# A hash over the whole file in a patch hashed by its tail (manifest full_hash 0): 'F' + the hex digest. Files on FAT
# carry it (see compute_changes); digests are lowercase hex, so the mark cannot be one.
_FULL_HASH_MARK = 'F'

def _full_marked(state):
	"""True when state is a file state whose hash carries the full-hash mark (_FULL_HASH_MARK)."""
	if not state.startswith('f:'):
		return False
	fields = state.split(':')
	return len(fields) == 8 and fields[6].startswith(_FULL_HASH_MARK)
CHANGES_HEADER = '#hpcp-changes'
CHANGES_VERSION = 1
ChangeRow = namedtuple('ChangeRow', 'op path old new')
_FIELD_UNESCAPES = {'\\': '\\', 't': '\t', 'n': '\n', 'r': '\r'}

def _escape_field(text):
	"""Escape backslash, tab, newline and carriage return so text fits in one TSV field."""
	return text.replace('\\', '\\\\').replace('\t', '\\t').replace('\n', '\\n').replace('\r', '\\r')

def _unescape_field(text):
	"""Exact inverse of _escape_field. Raises ValueError on an unknown or dangling escape."""
	if '\\' not in text:
		return text
	out = []
	index = 0
	while index < len(text):
		char = text[index]
		if char != '\\':
			out.append(char)
			index += 1
			continue
		if index + 1 >= len(text) or text[index + 1] not in _FIELD_UNESCAPES:
			raise ValueError(f'bad escape in {text!r}')
		out.append(_FIELD_UNESCAPES[text[index + 1]])
		index += 2
	return ''.join(out)

def decode_state(state):
	"""Parse an entry state string.

	Returns None for '-' (absent), {'type': '?'} for '?' (unknown), otherwise a dict:
	files f:size:mtime_ns:mode:uid:gid:hash:xattr, directories d:mode:uid:gid:xattr,
	symlinks l:target (target escaped). Raises ValueError on anything else.
	"""
	if state == '-':
		return None
	if state == '?':
		return {'type': '?'}
	kind, sep, rest = state.partition(':')
	if not sep:
		raise ValueError(f'bad entry state {state!r}')
	if kind == 'l':
		return {'type': 'l', 'target': _unescape_field(rest)}
	fields = rest.split(':')
	if kind == 'f' and len(fields) == 7:
		size, mtime_ns, mode, uid, gid, file_hash, xattr = fields
		return {'type': 'f', 'size': int(size), 'mtime_ns': int(mtime_ns), 'mode': int(mode, 8),
			'uid': int(uid), 'gid': int(gid), 'hash': file_hash, 'xattr': xattr}
	if kind == 'd' and len(fields) == 4:
		mode, uid, gid, xattr = fields
		return {'type': 'd', 'mode': int(mode, 8), 'uid': int(uid), 'gid': int(gid), 'xattr': xattr}
	raise ValueError(f'bad entry state {state!r}')

def encode_state(info):
	"""Inverse of decode_state()."""
	if info is None:
		return '-'
	kind = info['type']
	if kind == '?':
		return '?'
	if kind == 'l':
		return 'l:' + _escape_field(info['target'])
	if kind == 'd':
		return f"d:{info['mode']:o}:{info['uid']}:{info['gid']}:{info['xattr']}"
	if kind == 'f':
		return (f"f:{info['size']}:{info['mtime_ns']}:{info['mode']:o}:{info['uid']}:{info['gid']}:"
			f"{info['hash']}:{info['xattr']}")
	raise ValueError(f'bad entry state type {kind!r}')

_TZ_STEP_NS = 15 * 60 * 10**9
_TZ_MAX_NS = 24 * 3600 * 10**9

def _tz_shift_close(a_ns, b_ns):
	"""True when a_ns and b_ns are a whole number of 15-minute steps apart (at most 24 hours), within the usual
	timestamp tolerance: one FAT timestamp read under two timezone settings (sys_tz, tz=, time_offset=)."""
	shift = int(round((a_ns - b_ns) / _TZ_STEP_NS)) * _TZ_STEP_NS
	return 0 < abs(shift) <= _TZ_MAX_NS and _mtimes_agree(a_ns, b_ns + shift)

def states_equal(a, b, compare_hash=True, metadata=True, full_hash=False, tz_tolerant=False):
	"""True when two entry states describe the same entry.

	Directories ignore mtime; files allow the timestamp-precision tolerance; an xattr
	digest of '-' on either side is not compared; '?' never equals anything.
	With compare_hash False neither the content hash nor the xattr digest is compared
	(both come from the same hasher). With metadata False mode, owner and xattrs are not
	compared: on FAT, exFAT and NTFS they come from mount options, not the filesystem.
	With tz_tolerant (a FAT section or scope: FAT stores local times) a whole number of 15-minute steps (at most 24
	hours) between file mtimes is tolerated when the hashes match and cover the whole file: a FAT time read under
	another timezone setting. The hashes cover the whole file when its size is at most HASH_SIZE, when they carry the
	full-hash mark (_FULL_HASH_MARK), or with full_hash; past HASH_SIZE only the file's tail is hashed, and a head
	edit would pass. NTFS stores UTC times and exFAT records the offset: no tolerance there.
	"""
	if a == '?' or b == '?':
		return False
	if a == b:
		return True
	info_a, info_b = decode_state(a), decode_state(b)
	if info_a is None or info_b is None or info_a['type'] != info_b['type']:
		return False
	if info_a['type'] == 'l':
		return info_a['target'] == info_b['target']
	if metadata and (info_a['mode'], info_a['uid'], info_a['gid']) != (info_b['mode'], info_b['uid'], info_b['gid']):
		return False
	if metadata and compare_hash and info_a['xattr'] != '-' and info_b['xattr'] != '-' and info_a['xattr'] != info_b['xattr']:
		return False
	if info_a['type'] == 'd':
		return True
	if info_a['size'] != info_b['size']:
		return False
	if compare_hash and info_a['hash'] != info_b['hash']:
		return False
	if _mtimes_agree(info_a['mtime_ns'], info_b['mtime_ns']):
		return True
	# FAT stores local times: read under another timezone setting the same file shows a whole-step offset. Only
	# FAT comparisons whose hashes confirmed the whole content accept it.
	return (tz_tolerant and compare_hash and info_a['hash'] not in ('', '-')
		and (full_hash or info_a['hash'].startswith(_FULL_HASH_MARK) or info_a['size'] <= HASH_SIZE)
		and _tz_shift_close(info_a['mtime_ns'], info_b['mtime_ns']))

def _hash_algo_name():
	return 'xxh64' if xxhash_available else 'blake2b'

def _new_hasher():
	return xxhash.xxh64() if xxhash_available else hashlib.blake2b()

_PORTABLE_SYSTEM_XATTRS = frozenset(('system.posix_acl_access', 'system.posix_acl_default', 'security.capability'))

# The xattrs macOS puts on a file by itself: Gatekeeper's quarantine, the Launch Services' last-use date, the provenance tag of
# the app that made it, and the sandbox's access list (com.apple.macl, which SIP guards). A rerun carries the source's, and never
# removes a landing's. A -co rewrite beside carries the old file's lastuseddate, provenance and macl where they can be set (not
# its quarantine mark, which belongs to the content and comes from the source: _mac_xattr_kind), and never removes one the
# system put on the new file (_carry_over).
_MAC_OWN_XATTRS = frozenset(('com.apple.quarantine', 'com.apple.lastuseddate#PS', 'com.apple.provenance', 'com.apple.macl'))

def _is_portable_xattr(name):
	"""True for xattrs a copy or a patch image can carry: user.*, POSIX ACLs and file capabilities.

	Filesystem-synthesized names (system.nfs4_acl, lustre.*, trusted.*, security.selinux, ...)
	are not portable and are ignored.
	"""
	if _XATTRS is not None and _XATTRS[0] is _mac_listxattr:
		# macOS: every name a program sets, but the marks the system keeps on a file by itself (it puts some back on a written
		# file, and guards others): a rerun that removed one would only fight it. The first test leaves out its own hidden names
		# (com.apple.system.*), the second those marks.
		return not name.startswith('com.apple.system.') and name not in _MAC_OWN_XATTRS
	return name.startswith('user.') or name in _PORTABLE_SYSTEM_XATTRS

def _xattr_digest(path):
	"""Hex digest of the portable xattrs of path (see _is_portable_xattr; symlinks not followed).

	Returns None when the platform or the filesystem does not support xattrs.
	"""
	if not hasattr(os, 'listxattr'):
		return None
	try:
		names = os.listxattr(path, follow_symlinks=False)
	except OSError as e:
		if e.errno in (errno.ENOTSUP, errno.EOPNOTSUPP):
			return None
		raise
	hasher = _new_hasher()
	for name in sorted((name for name in names if _is_portable_xattr(name)), key=os.fsencode):
		try:
			value = os.getxattr(path, name, follow_symlinks=False)
		except OSError as e:
			if e.errno in (errno.ENODATA, errno.EPERM, errno.EACCES, errno.ENOTSUP):
				continue
			raise
		hasher.update(os.fsencode(name) + b'\0' + struct.pack('>Q', len(value)) + value)
	return hasher.hexdigest()

def get_entry_state(path, full_hash=False, read_xattrs=True, mark_full=False, stats=None):
	"""State string of one path (see decode_state). Missing paths, including ones below a
	regular file, are '-'; any other read failure is recorded with eprint and returns '?' (unknown).
	An existing entry that is not a regular file, directory or symlink (FIFO, socket, device)
	is '?' too, without an error: hpcp ignores special files, but they are not absent.
	mark_full: hash a regular file in full and mark the hash (_FULL_HASH_MARK), unless full_hash already hashes every file in full.
	stats: a dict; a regular file's _scan_stat values, from the lstat taken before the file is read, are stored under path.
	"""
	path = path.rstrip(os.sep) or os.sep
	try:
		st = os.lstat(path)
		if stat.S_ISLNK(st.st_mode):
			return encode_state({'type': 'l', 'target': os.readlink(path)})
		xattr = (_xattr_digest(path) if read_xattrs else None) or '-'
		if stat.S_ISDIR(st.st_mode):
			return encode_state({'type': 'd', 'mode': st.st_mode, 'uid': st.st_uid, 'gid': st.st_gid, 'xattr': xattr})
		if stat.S_ISREG(st.st_mode):
			if stats is not None:
				stats[path] = _scan_stat(st)
			# hash_file is lru_cached and would return a stale hash for a same-size rewrite.
			file_hash = hash_file.__wrapped__(path, st.st_size, full_hash or mark_full) or '-'
			if mark_full and not full_hash and file_hash != '-':
				file_hash = _FULL_HASH_MARK + file_hash
			return encode_state({'type': 'f', 'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'mode': st.st_mode,
				'uid': st.st_uid, 'gid': st.st_gid, 'hash': file_hash, 'xattr': xattr})
	except (FileNotFoundError, NotADirectoryError):
		return '-'
	except OSError as e:
		eprint(f'Entry state error: cannot read {path}: {e}')
		return '?'
	return '?'

def _remove_stale_xattrs(src, dest):
	"""Remove portable xattrs (user.*, POSIX ACLs, capabilities) that dest has and src does not.

	shutil.copystat() and cp -a copy and overwrite xattrs but never remove one. src: a path (never followed), or the
	descriptor copy_file holds the source by (_source_io). dest: a path (never followed), or
	a descriptor (a rewrite in place). Non-portable, filesystem-internal names are never removed. Skipped under
	CONTENT_ONLY; unsupported, forbidden or already-gone removals are ignored.
	"""
	if CONTENT_ONLY or not hasattr(os, 'listxattr'):
		return
	how = {} if isinstance(dest, int) else {'follow_symlinks': False}  # Python refuses follow_symlinks with a descriptor
	src, src_how = _source_io(src)
	try:
		src_names = set(os.listxattr(src, **src_how))
		dest_names = os.listxattr(dest, **how)
	except OSError:
		return
	for name in dest_names:
		if name in src_names or not _is_portable_xattr(name):
			continue
		try:
			os.removexattr(dest, name, **how)
		except OSError as e:
			if e.errno not in _XATTR_NOT_REMOVED:
				raise

_OP_ORDER = {'D': 0, 'A': 1, 'M': 2}

def sort_change_rows(rows):
	"""Deterministic order: D, then A, then M; natural path order within each op."""
	return sorted(rows, key=lambda row: (_OP_ORDER[row.op], _natural_key(row.path)))

def _check_key(key):
	"""Reject keys that could escape the patch root."""
	if key == './':
		return
	if not key or key.startswith('/') or '\0' in key:
		raise ValueError(f'unsafe path {key!r}')
	if any(part in ('', '.', '..') for part in key.rstrip('/').split('/')):
		raise ValueError(f'unsafe path {key!r}')

class _NewName(str):
	"""The name of a file that is only ever made anew: one hpcp made up itself (_own_list_name), in a directory where another may
	have put a file or a link at it."""
	__slots__ = ()

def _own_list_name(new, base, tar):
	"""A name for -dfl's list where none is given, in the working directory: DIFF_new_TO_base_<time>_file_list.txt."""
	start = f'DIFF_{new}_TO_{base}_{int(time.time())}'
	for number in itertools.count():
		name = f"{start}{f'_{number}' if number else ''}_{'tar_' if tar else ''}file_list.txt"
		if not os.path.lexists(name):
			return _NewName(name)

def _open_names(path, mode):
	"""A list of file names (changes.tsv, the manifest) opened as text that holds each name's own bytes (os.fsencode's: the
	filesystem encoding and its error handler), under any locale, so a name read back is the name written and the file it names
	is found. UTF-8 held other bytes than the file's under Latin-1, EUC-JP or KOI8-R, and an apply read them as names that are
	no file's. disk.tsv holds tool output (labels, GPT names, which multiCMD decodes as UTF-8) and stays UTF-8. A _NewName is made,
	and what is there by then is never written (FileExistsError)."""
	mode = 'x' if isinstance(path, _NewName) else mode
	return open(path, mode, encoding=sys.getfilesystemencoding(), errors=sys.getfilesystemencodeerrors(), newline='\n')

def _wrote_utf8_names(meta):
	"""Whether the hpcp that made a patch (its manifest's hpcp_version) wrote its change list as UTF-8 whatever the locale:
	every one before 9.87. A manifest without a version it can read is taken as written now."""
	try:
		return tuple(int(part) for part in str(meta.get('hpcp_version', '')).split('.')[:2]) < (9, 87)
	except ValueError:
		return False

def _utf8_name_line(line):
	"""A line of a change list hpcp wrote before 9.87 (UTF-8 whatever the locale), given as its bytes read by this locale
	(_open_names): read as 9.86 read it (UTF-8, then spelled by this locale: under Latin-1, the name 9.86 applied), and where
	this locale cannot spell that (LANG unset, where 9.86 stopped with a UnicodeEncodeError), as it stands: the line's own
	bytes."""
	try:
		# through the name's bytes and back: the spelling a listing gives that name here
		return os.fsdecode(os.fsencode(os.fsencode(line).decode('utf-8', 'surrogateescape')))
	except UnicodeError:
		return line

def write_changes(target, rows):
	"""Write rows to target in changes.tsv format (also the -dfl output format)."""
	with _open_names(target, 'w') as f:
		f.write(f'{CHANGES_HEADER}\t{CHANGES_VERSION}\n')
		f.write('#op\tpath\told\tnew\n')
		for row in sort_change_rows(rows):
			f.write(f'{row.op}\t{_escape_field(row.path)}\t{row.old}\t{row.new}\n')

def read_changes(source, utf8_names=False):
	"""Read a changes.tsv file into ChangeRows. Raises RuntimeError('Patch format error: ...'). utf8_names: written by an hpcp
	before 9.87 (_wrote_utf8_names), whose names are read as it read them (_utf8_name_line)."""
	rows = []
	with _open_names(source, 'r') as f:
		header = f.readline().rstrip('\n').split('\t')
		if len(header) != 2 or header[0] != CHANGES_HEADER:
			raise RuntimeError(f'Patch format error: {source} is not an hpcp change list')
		try:
			change_version = int(header[1])
		except ValueError:
			raise RuntimeError(f'Patch format error: {source} has a bad change list version {header[1]!r}')
		if change_version > CHANGES_VERSION:
			raise RuntimeError(f'Patch format error: {source} has change list version {change_version}, newer than supported {CHANGES_VERSION}')
		for line_number, line in enumerate(f, start=2):
			line = line.rstrip('\n')
			if not line or line.startswith('#'):
				continue
			if utf8_names:
				line = _utf8_name_line(line)
			fields = line.split('\t')
			if len(fields) != 4 or fields[0] not in _OP_ORDER:
				raise RuntimeError(f'Patch format error: {source} line {line_number} is malformed')
			try:
				path = _unescape_field(fields[1])
				_check_key(path)
				decode_state(fields[2])
				decode_state(fields[3])
			except ValueError as e:
				raise RuntimeError(f'Patch format error: {source} line {line_number}: {e}')
			rows.append(ChangeRow(fields[0], path, fields[2], fields[3]))
	return rows

_SECTION_NAME_RE = re.compile(r'part[1-9][0-9]*')
_SHA256_RE = re.compile(r'[0-9a-f]{64}')
_PART_NUMBER_RE = re.compile(r'[1-9][0-9]*')
_ASCII_DIGITS_RE = re.compile(r'[0-9]+')

def write_manifest(target, meta):
	"""Write meta as key/value TSV.

	'sections' is a list of (name, payload_dir, changes_file) and 'raws' a list of
	(name, file, old_sha256, new_sha256, size); both are written as repeatable lines.
	"""
	with _open_names(target, 'w') as f:
		for key, value in meta.items():
			if key not in ('sections', 'raws'):
				f.write(f'{key}\t{_escape_field(str(value))}\n')
		for name, payload_dir, changes_file in meta.get('sections', []):
			f.write(f'section\t{_escape_field(name)}\t{_escape_field(payload_dir)}\t{_escape_field(changes_file)}\n')
		for raw in meta.get('raws', []):
			f.write('raw\t' + '\t'.join(_escape_field(str(field)) for field in raw) + '\n')

def _check_raw_entry(fields):
	"""Validate one manifest raw line (name, file, old, new, size); returns it with size as int."""
	name, raw_file, old_sha, new_sha, size = fields
	bare = raw_file[len('raw/'):] if raw_file.startswith('raw/') else ''
	if not (name == 'mbr' or _SECTION_NAME_RE.fullmatch(name)):
		raise ValueError(f'bad raw area name {name!r}')
	if not bare or '/' in bare or bare in ('.', '..'):
		raise ValueError(f'bad raw payload file {raw_file!r}')
	if not (_SHA256_RE.fullmatch(old_sha) and _SHA256_RE.fullmatch(new_sha)):
		raise ValueError('bad raw area hash')
	if not _ASCII_DIGITS_RE.fullmatch(size):
		raise ValueError(f'bad raw area size {size!r}')
	return (name, raw_file, old_sha, new_sha, int(size))

def read_manifest(source):
	"""Read a manifest. Values are strings; 'sections' and 'raws' are lists of tuples.

	Unknown keys are kept and ignored by callers. Raw entries and the disk table are only
	valid in a layout disk manifest (format_version 2).
	"""
	meta = {'sections': [], 'raws': []}
	seen_keys = set()
	with _open_names(source, 'r') as f:
		for line in f:
			line = line.rstrip('\n')
			if not line or line.startswith('#'):
				continue
			try:
				fields = [_unescape_field(field) for field in line.split('\t')]
			except ValueError as e:
				raise RuntimeError(f'Patch format error: {source}: {e}')
			if fields[0] == 'section' and len(fields) == 4:
				name, payload_dir, changes_file = fields[1:]
				try:
					if not name or '/' in name:
						raise ValueError('bad section name')
					if payload_dir != '.':
						_check_key(payload_dir)
					if not changes_file or '/' in changes_file or changes_file in ('.', '..'):
						raise ValueError('bad changes file')
				except ValueError:
					raise RuntimeError(f'Patch format error: {source} has an unsafe section line {line!r}')
				meta['sections'].append(tuple(fields[1:]))
			elif fields[0] == 'raw' and len(fields) == 6:
				try:
					meta['raws'].append(_check_raw_entry(fields[1:]))
				except ValueError as e:
					raise RuntimeError(f'Patch format error: {source} has an unsafe raw line {line!r}: {e}')
			elif fields[0] not in ('section', 'raw') and len(fields) == 2:
				key, value = fields
				if key in ('sections', 'raws'):
					raise RuntimeError(f'Patch format error: {source} uses reserved key {key}')
				if key in seen_keys:
					raise RuntimeError(f'Patch format error: {source} has a duplicate key {key!r}')
				seen_keys.add(key)
				meta[key] = value
			else:
				raise RuntimeError(f'Patch format error: {source} has a malformed line {line!r}')
	if meta.get('format') != 'hpcp-diff':
		raise RuntimeError(f'Patch format error: {source} is not an hpcp-diff manifest')
	try:
		format_version = int(meta.get('format_version', ''))
	except ValueError:
		raise RuntimeError(f'Patch format error: {source} has a bad format_version')
	if format_version > DIFF_FORMAT_VERSION:
		raise RuntimeError(f'Patch format error: {source} uses format version {format_version}, newer than supported {DIFF_FORMAT_VERSION}')
	if meta.get('layout') == 'disk':
		if format_version < 2:
			raise RuntimeError(f'Patch format error: {source} has layout disk but format version {format_version}')
		for name, payload_dir, changes_file in meta['sections']:
			if not _SECTION_NAME_RE.fullmatch(name) or payload_dir != name or changes_file != name + '.changes.tsv':
				raise RuntimeError(f'Patch format error: {source} has a bad disk section {name!r}')
		for kind, names in (('section', [section[0] for section in meta['sections']]), ('raw area', [raw[0] for raw in meta['raws']])):
			if len(set(names)) != len(names):
				raise RuntimeError(f'Patch format error: {source} names a {kind} twice')
		disk_file = meta.get('disk', '')
		if not disk_file or '/' in disk_file or disk_file in ('.', '..'):
			raise RuntimeError(f'Patch format error: {source} has no valid disk table entry')
	elif meta['raws'] or 'disk' in meta:
		raise RuntimeError(f'Patch format error: {source} has raw areas or a disk table outside layout disk')
	return meta

DISK_HEADER = '#hpcp-disk'
DISK_VERSION = 1
DiskRow = namedtuple('DiskRow', 'kind number field old new')
_DISK_FIELDS = ('guid', 'sector_size')
_PART_FIELDS = ('kind', 'type_guid', 'unique_guid', 'name', 'attrs', 'size', 'fs_type', 'fs_uuid', 'fs_label', 'fs_params')

def write_disk_tsv(target, rows):
	"""Write disk.tsv: escaped kind / number / field / old / new rows."""
	with open(target, 'w', encoding='utf-8', errors='surrogateescape', newline='\n') as f:
		f.write(f'{DISK_HEADER}\t{DISK_VERSION}\n')
		f.write('#kind\tnumber\tfield\told\tnew\n')
		for row in rows:
			f.write('\t'.join(_escape_field(str(value)) for value in row) + '\n')

def read_disk_tsv(source):
	"""Read disk.tsv into DiskRows. Raises RuntimeError('Patch format error: ...')."""
	rows = []
	# Tool output (labels, GPT names) that multiCMD decoded as UTF-8, written as UTF-8: read the same way, not as names.
	with open(source, 'r', encoding='utf-8', errors='surrogateescape', newline='\n') as f:
		header = f.readline().rstrip('\n').split('\t')
		if len(header) != 2 or header[0] != DISK_HEADER or not _ASCII_DIGITS_RE.fullmatch(header[1]):
			raise RuntimeError(f'Patch format error: {source} is not an hpcp disk table')
		if int(header[1]) > DISK_VERSION:
			raise RuntimeError(f'Patch format error: {source} has disk table version {header[1]}, newer than supported {DISK_VERSION}')
		for line_number, line in enumerate(f, start=2):
			line = line.rstrip('\n')
			if not line or line.startswith('#'):
				continue
			try:
				fields = [_unescape_field(field) for field in line.split('\t')]
			except ValueError as e:
				raise RuntimeError(f'Patch format error: {source} line {line_number}: {e}')
			if len(fields) != 5:
				raise RuntimeError(f'Patch format error: {source} line {line_number} is malformed')
			kind, number, field = fields[:3]
			ok = ((kind == 'disk' and number == '-' and field in _DISK_FIELDS) or
				(kind == 'part' and _PART_NUMBER_RE.fullmatch(number) and field in _PART_FIELDS))
			if not ok:
				raise RuntimeError(f'Patch format error: {source} line {line_number} has an unknown row {kind} {number} {field}')
			rows.append(DiskRow(*fields))
	return rows

def _logically_excluded(rel, logical_root, exclude, directory):
	"""True when rel (relative to a listed root; directory: it is one) or one of its ancestors matches exclude
	once placed under logical_root."""
	if rel in ('', '.'):
		return False
	parts = rel.split(os.sep)
	for depth in range(1, len(parts) + 1):
		if is_excluded(os.path.join(logical_root, *parts[:depth]), exclude, directory or depth < len(parts)):
			return True
	return False

def _listing_error_path(error):
	"""The path a recorded 'Listing error' names, or None (a crashed listing task names none)."""
	prefix, overlong = 'Listing error: ', ': path longer than 4096 characters, not listed'
	if not error.startswith(prefix):
		return None
	body = error[len(prefix):]
	if body.endswith(overlong):
		return body[:-len(overlong)]
	index = body.rfind(': [Errno ')
	return body[:index] if index > 0 else None

def _listing_error_excluded(error, root, logical_root, exclude):
	"""True when error is a 'Listing error' for a path below root that exclude leaves out (logically, see
	_logically_excluded)."""
	path = _listing_error_path(error)
	if path is None or not (path == root or path.startswith(root.rstrip(os.sep) + os.sep)):
		return False
	return _logically_excluded(os.path.relpath(path, root), logical_root, exclude, True)

def build_entry_map(root, prefix='', parents=None, exclude=None, logical_root=None,
		max_workers=multiprocessing.cpu_count(), parallel_file_listing=False):
	"""Map patch keys to absolute paths for one side of a diff.

	Keys are prefix + the path relative to root ('/'-separated, directories end with '/');
	root itself is keyed prefix, or './' when prefix is empty. parents adds extra
	{key: directory} entries (store-layout ancestors) when they exist. With logical_root,
	exclude is matched against logical_root + relative path instead of the physical path,
	so a base tree honours patterns written for the new tree. A root that is a symlink to a
	directory is listed from its target (keys stay relative, exclude is still matched
	against the given path). A missing root, or a symlink to anything else, yields only
	the existing parents.
	"""
	entries = {}
	for key, path in (parents or {}).items():
		if os.path.isdir(path) and not os.path.islink(path):
			entries[key] = path
	root = os.path.abspath(root)
	if os.path.islink(root) and os.path.isdir(root):
		if logical_root is None:
			logical_root = root
		root = os.path.realpath(root)
	if not os.path.isdir(root) or os.path.islink(root):
		return entries
	post_filter = bool(exclude) and logical_root is not None
	error_start = len(ERRORS)
	files, links, _, folders = get_file_list(root, exclude=None if post_filter else exclude, max_workers=max_workers,
		drop_cache=True, parallel_file_listing=parallel_file_listing)
	# The listing goes on past a directory it cannot read; a map without that directory's entries would show them as
	# deleted (or, on the base side, as added), so a patch or diff list made from it would be wrong.
	failures = [error for error in ERRORS[error_start:] if _is_failure(error)]
	if post_filter:
		# Listed without the excludes (matched below against logical paths): what they leave out does not count.
		failures = [error for error in failures if not _listing_error_excluded(error, root, logical_root, exclude)]
	if failures:
		raise RuntimeError(f'Listing error: {root} could not be listed completely ({len(failures)} error(s)); '
			'not comparing a partial tree: fix the paths above (or exclude them with -e) and re-run')
	entries[prefix or './'] = root
	for paths, is_dir in ((files, False), (links, False), (folders, True)):
		for path in paths:
			rel = os.path.relpath(path, root)
			if rel == '.':
				continue
			if post_filter and _logically_excluded(rel, logical_root, exclude, is_dir):
				continue
			entries[prefix + rel.replace(os.sep, '/') + ('/' if is_dir else '')] = path
	return entries

def _source_entry_map(src, exclude=None, max_workers=multiprocessing.cpu_count(), parallel_file_listing=False):
	"""build_entry_map for one source of a compare, keyed where the copy lands it. A source from a list is keyed by its
	landing, with the directories that path implies; a file or a link in a list is an entry of its own."""
	if not isinstance(src, _ListedSource):
		return build_entry_map(src, _trim_prefix(src), exclude=exclude, max_workers=max_workers, parallel_file_listing=parallel_file_listing)
	landing = src.landing.replace(os.sep, '/')
	entries = {}
	for source, parent in _implied_parents(src):
		if os.path.isdir(source) and not os.path.islink(source):
			entries[parent.replace(os.sep, '/') + '/'] = os.path.abspath(source)
	if os.path.isdir(src) and not os.path.islink(src):
		entries.update(build_entry_map(src, landing + '/' if landing else '', exclude=exclude, max_workers=max_workers, parallel_file_listing=parallel_file_listing))
	elif not (exclude and is_excluded(src, exclude)):
		entries[landing] = os.path.abspath(src)
	return entries

def _store_layout_parents(new_dir, store_root):
	"""Ancestors of new_dir except '/', as ({key: live directory}, {key: directory inside the store})."""
	new_parents, base_parents = {}, {}
	parent = os.path.dirname(os.path.abspath(new_dir))
	while parent != os.path.dirname(parent):
		rel = os.path.relpath(parent, os.sep)
		key = rel.replace(os.sep, '/') + '/'
		new_parents[key] = parent
		base_parents[key] = os.path.join(store_root, rel)
		parent = os.path.dirname(parent)
	return new_parents, base_parents

def build_store_maps(new_dir, store_root, exclude=None, max_workers=multiprocessing.cpu_count(), parallel_file_listing=False):
	"""Entry maps for a directory against a -di image store mounted at store_root ('store' layout).

	-di keeps files at their absolute source path, so keys are relative to '/' and the base
	side is limited to new_dir's own subtree (plus its parent directories) inside the store.
	"""
	new_dir = os.path.abspath(new_dir)
	rel = os.path.relpath(new_dir, os.sep)
	prefix = '' if rel == '.' else rel.replace(os.sep, '/') + '/'
	new_parents, base_parents = _store_layout_parents(new_dir, store_root)
	new_map = build_entry_map(new_dir, prefix, new_parents, exclude, None, max_workers, parallel_file_listing)
	base_root = store_root if rel == '.' else os.path.join(store_root, rel)
	base_map = build_entry_map(base_root, prefix, base_parents, exclude, new_dir, max_workers, parallel_file_listing)
	return new_map, base_map

def build_root_maps(new_root, base_root, exclude=None, max_workers=multiprocessing.cpu_count(), parallel_file_listing=False):
	"""Entry maps for two trees compared root to root ('root' layout)."""
	new_map = build_entry_map(new_root, '', None, exclude, None, max_workers, parallel_file_listing)
	base_map = build_entry_map(base_root, '', None, exclude, os.path.abspath(new_root), max_workers, parallel_file_listing)
	return new_map, base_map

def build_rooted_maps(new_root, base_root, exclude=None, max_workers=multiprocessing.cpu_count(), parallel_file_listing=False):
	"""Entry maps for two mounted filesystems compared root to root ('root' layout: -si images, -dd -diff sections),
	exclude matched against '/' + the path inside each filesystem (_rooted_excludes). Each side is listed with its own
	rooted patterns, so an excluded directory is skipped, not walked, on both sides."""
	exclude = frozenset(exclude or ())
	new_map = build_entry_map(new_root, '', None, _rooted_excludes(exclude, new_root), None, max_workers, parallel_file_listing)
	base_map = build_entry_map(base_root, '', None, _rooted_excludes(exclude, base_root), None, max_workers, parallel_file_listing)
	return new_map, base_map

def _states_chunk(paths, full_hash, read_xattrs, hash_size, marked=frozenset(), stat_paths=None):
	"""Worker body for _states_for_paths: states, the errors recorded while computing them, and the _scan_stat values
	of the regular files among stat_paths (None: no stats; {} comes back).

	hash_size is the caller's HASH_SIZE; a worker that did not fork from the caller
	(spawn / forkserver) would otherwise hash with the module default.
	"""
	global HASH_SIZE
	HASH_SIZE = hash_size
	error_start = len(ERRORS)
	stats = {} if stat_paths is not None else None
	states = {path: get_entry_state(path, full_hash, read_xattrs, path in marked, stats if stats is not None and path in stat_paths else None)
		for path in paths}
	errors = ERRORS[error_start:]
	del ERRORS[error_start:]
	return states, errors, stats or {}

def _states_for_paths(paths, full_hash=False, read_xattrs=True, max_workers=1, marked=frozenset(), stats=None, stat_paths=()):
	"""{path: state} for every path; parallel chunks on a ProcessPoolExecutor for large sets. Paths in marked are
	hashed in full with the mark (see get_entry_state). stats: a dict filled with the _scan_stat values of the regular
	files among stat_paths (only those: the dict grows with them, not with the number of paths)."""
	paths = list(paths)
	if max_workers <= 1 or len(paths) < 256:
		return {path: get_entry_state(path, full_hash, read_xattrs, path in marked, stats if path in stat_paths else None)
			for path in paths}
	chunk_size = max(64, len(paths) // (max_workers * 4) + 1)
	states = {}
	with _pool(max_workers) as executor:
		futures = set()
		for index in range(0, len(paths), chunk_size):
			chunk = paths[index:index + chunk_size]
			futures.add(_submit_task(executor, _states_chunk, chunk, full_hash, read_xattrs, HASH_SIZE,
				frozenset(path for path in chunk if path in marked),
				frozenset(path for path in chunk if path in stat_paths) if stats is not None else None))
		while futures:
			# A crash is raised once every job the wait handed over is read: their lines, which only this loop prints, are not lost
			# (9.98 lost those of the jobs after the crash in the same batch).
			crashed = None
			for future in _wait(futures, executor):
				futures.discard(future)
				result, _, crash = _settled(future)
				if crash is not None:
					if crashed is None:
						crashed = crash
					continue
				chunk_states, chunk_errors, chunk_stats = result
				states.update(chunk_states)
				ERRORS.extend(chunk_errors)
				if stats is not None:
					stats.update(chunk_stats)
			if crashed is not None:
				raise RuntimeError(f"General Exception: the entries' states could not be read: {crashed}")
	return states

def compute_changes(new_map, base_map, full_hash=False, max_workers=multiprocessing.cpu_count(), read_xattrs=True, metadata=True,
		fat_paths=frozenset(), scan=None):
	"""Rows that turn base_map's tree into new_map's tree, sorted D / A / M.

	With metadata False (see states_equal) a mode, owner or xattr difference alone is no change.
	fat_paths: paths (values of either map) on FAT. A key whose path on either side is one is compared like a FAT
	section: by content only and with the timezone tolerance, its files on both sides hashed in full and marked
	(_FULL_HASH_MARK; unless full_hash already hashes every file in full), so the tolerance holds past HASH_SIZE.
	scan: a dict, filled for the payload re-check (_rows_to_recheck): 'started_ns', the wall clock before any state is read, and
	'stats', {key: _scan_stat values} of the A / M file rows' new-side files, from the lstat taken before each was read.
	"""
	keys = set(new_map) | set(base_map)
	fat_keys = {key for key in keys if new_map.get(key) in fat_paths or base_map.get(key) in fat_paths} if fat_paths else set()
	marked = set() if full_hash else {tree[key] for tree in (new_map, base_map) for key in fat_keys if key in tree}
	stats = None
	if scan is not None:
		scan['started_ns'] = _wall_clock_ns()
		stats = {}
	states = _states_for_paths(set(new_map.values()) | set(base_map.values()), full_hash=full_hash,
		read_xattrs=read_xattrs and metadata, max_workers=max_workers, marked=marked, stats=stats,
		stat_paths=set(new_map.values()) if scan is not None else ())
	rows = []
	for key in keys:
		new_state = states[new_map[key]] if key in new_map else '-'
		old_state = states[base_map[key]] if key in base_map else '-'
		# A read failure (already recorded) or a special file: a guessed row could delete or add real files.
		if new_state == '?' or old_state == '?':
			continue
		if new_state == '-' and old_state == '-':
			continue
		if old_state == '-':
			rows.append(ChangeRow('A', key, '-', new_state))
		elif new_state == '-':
			rows.append(ChangeRow('D', key, old_state, '-'))
		elif old_state[0] != new_state[0]:
			rows.append(ChangeRow('D', key, old_state, '-'))
			rows.append(ChangeRow('A', key, '-', new_state))
		elif not states_equal(old_state, new_state, metadata=metadata and key not in fat_keys, full_hash=full_hash,
				tz_tolerant=key in fat_keys):
			rows.append(ChangeRow('M', key, old_state, new_state))
	if scan is not None:
		# Only the rows the payload check can look at: the dict does not grow with the unchanged files.
		scan['stats'] = {row.path: stats[new_map[row.path]] for row in rows
			if row.op in ('A', 'M') and row.new.startswith('f:') and new_map[row.path] in stats}
	return sort_change_rows(rows)

def _printable_path(path):
	"""path for a terminal, on one line: undecodable bytes (surrogate-escaped) and control characters shown as backslash escapes."""
	return _controls_shown(path.encode('utf-8', 'surrogateescape').decode('utf-8', 'backslashreplace')).replace('\n', '\\n').replace('\t', '\\t')

def report_changes(rows, diff_file_list=None, tar_diff_file_list=False):
	"""Write diff_file_list (if given), then print the A / M / D lists and counts.

	The file is changes.tsv format, or with tar_diff_file_list a plain newline list of
	added / modified paths for `tar -T`; the root './' and modified directories are left
	out there, since tar would archive their whole subtree. GNU tar undoes backslash escapes in a line,
	and one that begins with a dash is an option to it: each line is written so that it is the
	name. The file is written first so a name the terminal cannot show never costs the list.
	"""
	if diff_file_list:
		if tar_diff_file_list:
			with _open_names(diff_file_list, 'w') as f:
				for row in rows:
					if (row.op == 'A' and row.path != './') or (row.op == 'M' and not row.path.endswith('/')):
						# (tar drops blanks before it looks for the dash.)
						f.write(('./' if row.path.lstrip().startswith('-') else '') + _escape_field(row.path) + '\n')
		else:
			write_changes(diff_file_list, rows)
	labels = (('A', 'Added (in src, not in dest)'), ('M', 'Modified'), ('D', 'Deleted (in dest, not in src)'))
	print('-'*80)
	for op, label in labels:
		print(f"{label}:")
		for row in rows:
			if row.op == op:
				print(_printable_path(row.path))
		print('-'*80)
	for op, label in labels:
		print(f"{label} count: {sum(1 for row in rows if row.op == op)}")
	if diff_file_list:
		print(f"Diff file list written to {diff_file_list}")

def _hash_hex_re():
	return re.compile(r'[0-9a-f]{16}' if xxhash_available else r'[0-9a-f]{128}')

# What -fl writes after a file's ':': an xxh64 or a blake2b digest (or nothing, with -hs 0).
_LIST_DIGEST_RE = re.compile(r'[0-9a-f]{16}|[0-9a-f]{128}')

def _colon_lines_name_live_links(lines, live_keys):
	"""For a list whose every line has a ':' but no digest and no bare 'path:' (a -hs 0 list of links only, or plain
	names that hold a ':'): True when more lines read as 'live path:target' than as a live path themselves."""
	as_links = sum(1 for line in lines if line not in live_keys
		and any(char == ':' and line[:index] in live_keys for index, char in enumerate(line)))
	return as_links > sum(1 for line in lines if line in live_keys)

def _parse_file_list_lines(lines, live_keys=()):
	"""Parse -fl style lines into {key: value}.

	value is the hash for files, the link target for symlinks, None when the list holds
	neither. A line ending in '/' is a directory. A line ending in ':<digest>' is a file, whatever
	algorithm made the digest, and in a hashed list so is 'path:' (made with -hs 0); only a digest of
	this system's algorithm is kept as the value, another one or none is None (not compared).
	A list is hashed when a line has a digest, or when a line is a bare 'path:' and every file and link
	line has a ':' (a -hs 0 list; an unhashed list has plain paths, which may all hold a ':' when the
	source root's name does); without either, the live tree decides (_colon_lines_name_live_links). In a hashed list the remaining lines are symlinks
	'path:target': the longest live key followed by ':' is the path, else the text before the first ':'.
	"""
	hex_re = _hash_hex_re()
	lines = [line for line in lines if line]
	entry_lines = [line for line in lines if not line.endswith('/')]
	live_keys = set(live_keys)
	hashed = (any(':' in line and _LIST_DIGEST_RE.fullmatch(line.rpartition(':')[2]) for line in entry_lines)
		or (bool(entry_lines) and all(':' in line for line in entry_lines)
			and (any(line.endswith(':') for line in entry_lines) or _colon_lines_name_live_links(entry_lines, live_keys))))
	entries = {}
	for line in lines:
		if line.endswith('/'):
			entries[line] = None
			continue
		path, sep, tail = line.rpartition(':')
		if sep and (_LIST_DIGEST_RE.fullmatch(tail) or (hashed and not tail)):
			entries[path] = tail if hex_re.fullmatch(tail) else None
			continue
		if hashed and ':' in line:
			key = None
			for index, char in enumerate(line):
				if char == ':' and line[:index] in live_keys:
					key = line[:index]
			if key is None:
				key = line.partition(':')[0]
			entries[key] = line[len(key) + 1:]
			continue
		entries[line] = None
	return entries

def _value_from_state(state):
	"""What a -fl list records for an entry: file hash, link target, or None."""
	info = decode_state(state)
	if info is None or info['type'] in ('d', '?'):
		return None
	if info['type'] == 'l':
		return info['target']
	return None if info['hash'] == '-' else info['hash']

def _rows_from_list_entries(new_entries, base_entries, new_states=None):
	"""Rows from -fl style entries; base states are unknown ('?')."""
	new_states = new_states or {}
	rows = []
	for key in set(new_entries) | set(base_entries):
		if key not in base_entries:
			rows.append(ChangeRow('A', key, '-', new_states.get(key, '?')))
		elif key not in new_entries:
			rows.append(ChangeRow('D', key, '?', '-'))
		else:
			new_value, base_value = new_entries[key], base_entries[key]
			if new_value is not None and base_value is not None and new_value != base_value:
				rows.append(ChangeRow('M', key, '?', new_states.get(key, '?')))
	return sort_change_rows(rows)

def _trim_prefix(path):
	"""Key prefix matching trim_paths(): a path without a trailing separator contributes its folder name."""
	if path.endswith(os.sep):
		return ''
	name = os.path.basename(os.path.normpath(path))
	return '' if name in ('', '.') else name + '/'

def _is_reserved_key(key):
	return key in (DIFF_DIR_NAME, DIFF_DIR_NAME + '/') or key.startswith(DIFF_DIR_NAME + '/')

def _key_path(root, key):
	"""Absolute path of key under root ('./' is root itself)."""
	parts = [part for part in key.rstrip('/').split('/') if part not in ('', '.')]
	return os.path.normpath(os.path.join(root, *parts)) if parts else os.path.normpath(root)

def _key_depth(key):
	return 0 if key == './' else key.rstrip('/').count('/') + 1

def _parent_keys(key):
	"""Directory keys above key, shallowest first: 'a/b/c' -> ['a/', 'a/b/']."""
	parts = key.rstrip('/').split('/')
	return ['/'.join(parts[:index]) + '/' for index in range(1, len(parts))]

def _remove_entry(path):
	"""Remove a file, symlink or whole directory tree; a missing path is fine."""
	try:
		if os.path.isdir(path) and not os.path.islink(path):
			_rmtree(path)
		else:
			os.unlink(path)
	except FileNotFoundError:
		pass

def _place_symlink(target, dest):
	if os.path.lexists(dest):
		_remove_entry(dest)
	_makedirs(os.path.dirname(dest), exist_ok=True)
	os.symlink(target, dest)

def _payload_bytes(rows):
	return sum(decode_state(row.new)['size'] for row in rows if row.op in ('A', 'M') and row.new.startswith('f:'))

def make_patch_meta(rows, new_name, base_name, layout, full_hash=False):
	"""Manifest fields for a new patch; 'volume' is filled in per volume by write_patch_metadata()."""
	return {
		'format': 'hpcp-diff',
		'format_version': (_FULL_HASH_FORMAT_VERSION if any(_full_marked(row.old) or _full_marked(row.new) for row in rows)
			else _SINGLE_FS_FORMAT_VERSION),
		'patch_id': uuid.uuid4().hex,
		'volume': '1/1',
		'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
		'hpcp_version': version,
		'new': new_name,
		'base': base_name,
		'hash_algo': _hash_algo_name(),
		'hash_size': HASH_SIZE,
		'full_hash': int(bool(full_hash)),
		'xattrs': int(hasattr(os, 'listxattr')),
		'layout': layout,
		'added': sum(1 for row in rows if row.op == 'A'),
		'modified': sum(1 for row in rows if row.op == 'M'),
		'deleted': sum(1 for row in rows if row.op == 'D'),
		'payload_bytes': _payload_bytes(rows),
		'sections': [('root', '.', 'changes.tsv')],
	}

def _payload_allocation(rows):
	"""Bytes a patch volume needs for rows: change list, allocation (not apparent size) and an inode each."""
	size = 2 * sum(len(row.path) + len(row.old) + len(row.new) + 8 for row in rows)
	for row in rows:
		if row.op in ('A', 'M'):
			# Allocation, not apparent size, plus the inode each entry needs (512 bytes on xfs).
			size += 512
			if row.new.startswith('f:'):
				size += _align_up(max(decode_state(row.new)['size'], 1))
			else:
				size += _IMAGE_BLOCK
	return size

def _claim_volume_names(output, count, first=None):
	"""Create every planned volume file exclusively (O_EXCL, O_NOFOLLOW); on a clash remove what this call created. first (-di, and a
	-dd image): the index of the first to create, with the mode the umask gives: 0 where nothing had the operator's name when
	the run began, 1 where a link has it (what that leads to is written)."""
	claimed = []
	names = [_split_dest_image_name(output, i) for i in range(first or 0, count)]
	for name in names:
		try:
			os.close(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600 if first is None else 0o666))
		except FileExistsError:
			for done in claimed:
				try:
					os.unlink(done)
				except OSError:
					pass
			if first is not None:
				there = [name for name in names if os.path.lexists(name)] or [name]
				raise RuntimeError(f"Invalid arguments: {', '.join(there)} already exist{'s' if len(there) == 1 else ''}, where a new {output} is to be made; nothing copied")
			raise RuntimeError(f'Diff image error: output {name} already exists')
		claimed.append(name)
	return claimed

def _source_resized(new_base, row):
	"""True when row's source under new_base is gone or no longer a regular file of the recorded size."""
	try:
		info = os.lstat(_key_path(new_base, row.path))
	except OSError:
		return True
	return not stat.S_ISREG(info.st_mode) or info.st_size != decode_state(row.new)['size']

# Filesystems where a write to a file moves its ctime, which nothing can set back: an unchanged ctime then shows the
# content did not change, outside the racy window (_racy_window_ns). The one exception is a store through a shared
# writable mapping to a page that is already dirty: it leaves ctime unchanged until writeback cleans the page. The
# window therefore covers twice the writeback horizon, and tmpfs (never written back) is not trusted. Everything else
# (FAT, exFAT, NTFS, FUSE, network filesystems) is hashed again. The window is a heuristic: under writeback backlog a
# page can stay dirty longer than twice the horizon, and a store into it then goes unseen.
_TRUSTED_CTIME_FS = frozenset(('ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'f2fs'))

def _read_vm_centisecs(name):
	"""int of /proc/sys/vm/<name>, None when it cannot be read or parsed."""
	try:
		with open('/proc/sys/vm/' + name) as f:
			return int(f.read().strip())
	except (OSError, ValueError):
		return None

def _racy_window_ns():
	"""How close to the scan's start (or after it) a scan-time ctime must be for its copy to be hashed again, in ns:
	twice the writeback horizon (vm.dirty_expire_centisecs + vm.dirty_writeback_centisecs), at least 2 s; 120 s when
	either cannot be read (no /proc); None when periodic writeback is off (dirty_writeback_centisecs 0): no ctime is
	trusted then."""
	expire, writeback = _read_vm_centisecs('dirty_expire_centisecs'), _read_vm_centisecs('dirty_writeback_centisecs')
	if expire is None or writeback is None or expire < 0 or writeback < 0:
		return 120 * 1000000000
	if writeback == 0:
		return None
	return max(2 * 1000000000, 2 * (expire + writeback) * 10000000)

def _wall_clock_ns():
	"""Wall-clock time in ns (time.time_ns needs Python 3.7)."""
	return int(time.time() * 1000000000)

def _scan_stat(st):
	"""The lstat values the payload re-check compares: device, inode, size, mtime and ctime (ns)."""
	return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

def _holding_mount(points, real_directory):
	"""The deepest mount holding real_directory: its own entry in points ({mount point without a trailing separator
	('' for '/'): mountinfo entry}) or the nearest parent's, looked up directory by directory up to '/', so the cost
	grows with the depth of the path, not with the number of mounts. None when no mount holds it."""
	key = real_directory.rstrip(os.sep)
	while True:
		if key in points:
			return points[key]
		if not key:
			return None
		key = key.rpartition(os.sep)[0]

def _rows_to_recheck(rows, new_base, scan):
	"""The rows (A / M file rows with a payload copy) whose copy _check_payload hashes again.

	On a filesystem whose superblock is read-only (mountinfo super options; it cannot change) only a row whose lstat now
	differs from the scan's (a row with no scan stat is left). On any other, a row whose source may have changed since
	the scan read it: its filesystem is not in _TRUSTED_CTIME_FS, the scan (compute_changes' scan dict) has no stat for
	it, its scan-time ctime lies within _racy_window_ns of the scan's start or later (any ctime when the window is
	None), or its lstat now differs from the scan's. A row's filesystem is the visible mount whose mount point is its source file itself (a bind of one file), else the deepest visible
	mount holding the real path of its source's parent directory; not the one holding the spelled path: a key can
	be spelled through a symlink (store layout)."""
	entries = _mountinfo_entries()
	hidden = _hidden_mounts(entries)
	scan = scan or {}
	stats, started = scan.get('stats', {}), scan.get('started_ns')
	window = _racy_window_ns()
	points = {entry['mount_point'].rstrip(os.sep): entry for index, entry in enumerate(entries) if index not in hidden}
	holders = {}
	def holder(source):
		# A mount on the file itself (a bind of one file) holds it; else the deepest mount holding its directory.
		directory, name = os.path.split(source)
		if directory not in holders:
			real_directory = os.path.realpath(directory).rstrip(os.sep)
			found = _holding_mount(points, real_directory)
			holders[directory] = (found, real_directory)
		found, real_directory = holders[directory]
		return points.get(real_directory + os.sep + name, found)
	recheck = []
	for row in rows:
		source = _key_path(new_base, row.path)
		entry = holder(source)
		before = stats.get(row.path)
		if entry is not None and 'ro' in entry.get('super_options', ()):
			# The window and the filesystem type do not matter on a read-only superblock; a moved stat still does (a mount
			# replaced at the same path, a directory swapped for a symlink into it, a remount read-only after a write).
			if before is None:
				continue
		elif (entry is None or entry['fstype'] not in _TRUSTED_CTIME_FS or before is None or started is None or window is None
				or before[4] >= started - window):
			recheck.append(row)
			continue
		try:
			now = _scan_stat(os.lstat(source))
		except OSError:
			now = None
		if now != before:
			recheck.append(row)
	return recheck

def _check_payload(rows, volume_roots, full_hash=False, max_workers=1, new_base=None, scan=None):
	"""Raise RuntimeError('Diff image error: ...') unless every A / M file row's payload is on a volume
	and still matches its row; every failing row is checked and reported in one error.

	copy_file_list_parallel records its failures in ERRORS and goes on (it skips full destinations too): a row
	with no copy of the recorded size on any volume is an incomplete payload, unless its source
	under new_base no longer has that size either (a live file that grew or went away). A live
	source can also change between the change scan and the copy at the same size; that copy
	would fail every apply's verify, so its hash (computed as the row's was, with HASH_SIZE and
	full_hash) and mtime are compared with the row. With full_hash (-fh) every copy is hashed again; otherwise
	only when its source may have changed since the scan read it (_rows_to_recheck; every copy when new_base is None).
	"""
	incomplete, changed, copies = [], [], {}
	for row in rows:
		if row.op not in ('A', 'M') or not row.new.startswith('f:'):
			continue
		# The copy an apply would take.
		copy = _payload_source(volume_roots, row)
		if copy is not None:
			copies[row] = copy
		elif new_base is not None and _source_resized(new_base, row):
			changed.append(row)
		else:
			incomplete.append(row.path)
	# With -fh every copy is hashed again, whatever its source (as up to 9.70): a copy that came out wrong with the
	# right size is caught here, before the patch exists, not by every apply's verify after it was written.
	# Copies of files on FAT (the full-hash mark) are always hashed again: they were hashed in full, and are the ones a changed source hurts most.
	recheck = set(copies) if full_hash or new_base is None else (
		{row for row in copies if _full_marked(row.new)} | set(_rows_to_recheck([row for row in copies if not _full_marked(row.new)], new_base, scan)))
	copies = {row: copy for row, copy in copies.items() if row in recheck}
	marked = {copy for row, copy in copies.items() if _full_marked(row.new)}
	states = _states_for_paths(set(copies.values()), full_hash=full_hash, read_xattrs=False, max_workers=max_workers, marked=marked) if copies else {}
	for row, copy in copies.items():
		# Hash and mtime, as an apply's verify compares them (mode and owner are not checked here).
		if not states_equal(states[copy], row.new, compare_hash=decode_state(row.new)['hash'] != '-', metadata=False, full_hash=full_hash):
			changed.append(row)
	problems = []
	if incomplete:
		problems.append(f'payload incomplete for {len(incomplete)} file(s), e.g. {incomplete[0]}')
	if changed:
		paths = [row.path for row in sort_change_rows(changed)]
		shown = ', '.join(paths[:10]) + (f' and {len(paths) - 10} more' if len(paths) > 10 else '')
		problems.append(f'{len(paths)} file(s) changed while the patch was built (e.g. {shown}); '
			'exclude them (-e) or generate from an offline copy')
	if problems:
		raise RuntimeError('Diff image error: ' + '; '.join(problems) + '; patch metadata not written')

def write_patch_metadata(volume_roots, rows, meta):
	"""Write .hpcp_diff/changes.tsv on every volume first, then each volume's manifest (volume k/n).

	All change lists are written before any manifest, so a manifest on any volume implies
	every volume already has its change list.
	"""
	total = len(volume_roots)
	for volume_root in volume_roots:
		diff_dir = os.path.join(volume_root, DIFF_DIR_NAME)
		_makedirs(diff_dir, exist_ok=True)
		write_changes(os.path.join(diff_dir, 'changes.tsv'), rows)
	for index, volume_root in enumerate(volume_roots, start=1):
		diff_dir = os.path.join(volume_root, DIFF_DIR_NAME)
		volume_meta = dict(meta)
		volume_meta['volume'] = f'{index}/{total}'
		write_manifest(os.path.join(diff_dir, 'manifest'), volume_meta)

def _build_payload(rows, new_base, volume_roots, max_workers=1, verbose=False, estimated_size=0, full_hash=False, scan=None):
	"""Copy the A / M payload of rows from new_base onto the volume roots and check it landed
	unchanged (_check_payload; full_hash as the rows were hashed).

	Every map key is relpath(path, new_base), so new_base is '/' for store layout and the
	new tree's root for root layout. scan: compute_changes' scan dict for these rows (see _rows_to_recheck).
	"""
	for row in rows:
		if _is_reserved_key(row.path):
			raise RuntimeError(f'Diff image error: {row.path} uses the reserved name {DIFF_DIR_NAME}')
	payload = [row for row in rows if row.op in ('A', 'M')]
	dir_keys = set()
	for row in payload:
		dir_keys.update(_parent_keys(row.path))
		if row.new.startswith('d:'):
			dir_keys.add(row.path)
	for key in sorted(dir_keys, key=_key_depth):
		for volume_root in volume_roots:
			_makedirs(_key_path(volume_root, key), exist_ok=True)
	files = [_key_path(new_base, row.path) for row in payload if row.new.startswith('f:')]
	if files:
		copy_file_list_parallel(files, [], new_base, list(volume_roots), max(1, max_workers), verbose=verbose,
			estimated_size=estimated_size)
	for row in payload:
		if row.new.startswith('l:'):
			_place_symlink(decode_state(row.new)['target'], _key_path(volume_roots[0], row.path))
	# Directories last and deepest first, so later writes cannot disturb their mtimes.
	for key in sorted(dir_keys, key=_key_depth, reverse=True):
		source = _key_path(new_base, key)
		if os.path.islink(source) and os.path.isdir(source):
			# A symlinked root is listed from its target (build_entry_map); take its metadata there too.
			source = os.path.realpath(source)
		sync_directory_metadata(source, [_key_path(volume_root, key) for volume_root in volume_roots])
	_check_payload(payload, volume_roots, full_hash, max_workers, new_base, scan)

def build_patch_tree(rows, new_base, volume_roots, meta, max_workers=1, verbose=False, scan=None):
	"""Copy the A / M payload of rows from new_base onto the volume roots, then write .hpcp_diff/.
	scan: compute_changes' scan dict for rows (see _rows_to_recheck)."""
	_build_payload(rows, new_base, volume_roots, max_workers, verbose, meta.get('payload_bytes', 0),
		str(meta.get('full_hash', 0)) == '1', scan=scan)
	write_patch_metadata(volume_roots, rows, meta)

PatchCheck = namedtuple('PatchCheck', 'row action found reason')

def _fold_name(name):
	"""name as a case-insensitive filesystem (FAT, exFAT, HFS+) compares it: each character upper-cased when that
	gives exactly one character, otherwise kept, so 'ß' stays apart from 'SS' as FAT keeps them."""
	return ''.join(char.upper() if len(char.upper()) == 1 else char for char in name)

def _under_removed(key, removed, target_root='', case_insensitive=False):
	"""True when key or one of its ancestors is a name some D row will remove.

	removed maps each removed name (folded when case_insensitive) to [(exact name, target path)]. A name that
	matches only after folding counts when the filesystem agrees: the key's own prefix is missing on the
	target, or is the very entry the D row removes (a fold may equate names the filesystem keeps apart).
	"""
	parts = key.rstrip('/').split('/')
	for index in range(1, len(parts) + 1):
		prefix = '/'.join(parts[:index])
		for name, path in removed.get(_fold_name(prefix) if case_insensitive else prefix, ()):
			if name == prefix:
				return True
			own = _key_path(target_root, prefix)
			if not os.path.lexists(own) or _same_entry(own, [path]):
				return True
	return False

def _spelled_on_disk(target_root, name, listings):
	"""name (a key without its trailing '/') as the target spells it; None when a component is missing. A component
	the directory lists exactly is used as is; otherwise it is matched with _fold_name. listings caches
	{directory: (set of names, {folded name: name})}."""
	directory, spelled = os.path.normpath(target_root), []
	for part in name.split('/'):
		if directory not in listings:
			try:
				names = os.listdir(directory)
			except OSError:
				names = []
			listings[directory] = (set(names), {_fold_name(entry): entry for entry in names})
		names, folded = listings[directory]
		entry = part if part in names else folded.get(_fold_name(part))
		if entry is None:
			return None
		spelled.append(entry)
		directory = os.path.join(directory, entry)
	return '/'.join(spelled)

def _unlisted_children(key, path, deleted_keys, case_insensitive=False):
	"""Children of directory path whose keys are not in deleted_keys; None when path cannot be listed.

	case_insensitive: deleted_keys are folded (_fold_name) and so is each child's key (a target that looks
	names up case-insensitively may spell an entry as it did before a case-only rename).
	"""
	prefix = '' if key == './' else key
	try:
		names = os.listdir(path)
	except OSError:
		return None
	unlisted = []
	for name in names:
		child = os.path.join(path, name)
		child_key = prefix + name + ('/' if os.path.isdir(child) and not os.path.islink(child) else '')
		if (_fold_name(child_key) if case_insensitive else child_key) not in deleted_keys:
			unlisted.append(child_key)
	return unlisted

def _rows_below_what_is_gone(rows, target_root):
	"""The D rows below a directory that rows remove too and that is no directory on the target: it is missing, or a link or a
	file has its place, as once the patch is applied. What such a row speaks of went with its directory, and what its path
	leads to now (app/f through app -> v2) is another entry, so it is absent, before the apply and after it."""
	gone = set()
	for row in rows:
		if row.op == 'D' and row.path.endswith('/'):
			try:
				directory = stat.S_ISDIR(os.lstat(_key_path(target_root, row.path)).st_mode)
			except (FileNotFoundError, NotADirectoryError):
				directory = False
			except OSError:
				continue  # it cannot be looked at: its own row says so
			if not directory:
				gone.add(row.path)
	return {row for row in rows if row.op == 'D' and any(parent in gone for parent in _parent_keys(row.path))} if gone else set()

def check_patch_target(rows, target_root, compare_hash=True, full_hash=False, max_workers=1, metadata=True, case_insensitive=False, tz_tolerant=False):
	"""Classify every row against target_root as 'apply', 'skip' or 'conflict'.

	D: target == old -> apply; absent (_rows_below_what_is_gone too), or already the replacing A row's state -> skip.
	A: absent -> apply; == new -> skip. M: == old -> apply; == new -> skip.
	Anything else is a conflict, as is a D directory holding entries the patch does not
	delete or one that cannot be listed.
	A and M rows are judged as the target will be after the applicable D rows: a name a D
	row removes (with or without the trailing '/'), and everything below it, counts as absent.
	metadata False compares content only (see states_equal). case_insensitive (a FAT, exFAT or HFS+
	target, which looks names up case-insensitively) compares names with _fold_name: a D directory's
	entries, the name a D row removes, and the A row that replaces a D row. A case-only rename (D on one
	spelling, A on another) is then a delete and a write; once applied (the target already spells the A
	row's name) both rows are skipped.
	Rows whose states carry the full-hash mark (_FULL_HASH_MARK) are compared with the target's file hashed in full and marked
	(only with compare_hash: no hash is compared otherwise).
	tz_tolerant: a FAT section (see states_equal).
	"""
	fold = _fold_name if case_insensitive else (lambda name: name)
	below_gone = _rows_below_what_is_gone(rows, target_root)
	paths = {row.path: _key_path(target_root, row.path) for row in rows if row not in below_gone}
	# Without hashes to compare (another algorithm) nothing is hashed in full.
	marked = {paths[row.path] for row in rows if row.path in paths and (_full_marked(row.old) or _full_marked(row.new))} if compare_hash else set()
	states = _states_for_paths(set(paths.values()), full_hash=full_hash, read_xattrs=metadata, max_workers=max_workers, marked=marked)
	same = functools.partial(states_equal, compare_hash=compare_hash, metadata=metadata, full_hash=full_hash, tz_tolerant=tz_tolerant)
	added_by_name = {fold(row.path.rstrip('/')): row for row in rows if row.op == 'A'}
	deleted_keys = {fold(row.path) for row in rows if row.op == 'D'}
	listings = {}
	checks = {}
	removed_names = {}
	for row in rows:
		if row.op != 'D':
			continue
		if row in below_gone:
			checks[row] = PatchCheck(row, 'skip', '-', 'already absent')
			continue
		name = row.path.rstrip('/')
		found = states[paths[row.path]]
		replacement = added_by_name.get(fold(name))
		if replacement is not None and replacement.path.rstrip('/') != name:
			# A case-only rename: the target's own spelling shows whether it already happened. Only the
			# components the two rows spell differently count: the node may spell the others its own way.
			spelled = _spelled_on_disk(target_root, name, listings)
			added = replacement.path.rstrip('/')
			if spelled is None or any(on_disk != new for on_disk, old, new in zip(spelled.split('/'), name.split('/'), added.split('/'))
					if old != new):
				replacement = None
		if found == '-':
			checks[row] = PatchCheck(row, 'skip', found, 'already absent')
			continue
		if replacement is not None and same(found, replacement.new):
			checks[row] = PatchCheck(row, 'skip', found, 'already replaced')
			continue
		removed_names.setdefault(fold(name), []).append((name, paths[row.path]))
		if not same(found, row.old):
			checks[row] = PatchCheck(row, 'conflict', found, 'changed on target')
			continue
		unlisted = _unlisted_children(row.path, paths[row.path], deleted_keys, case_insensitive) if found.startswith('d:') else []
		if unlisted is None:
			checks[row] = PatchCheck(row, 'conflict', found, 'cannot list directory')
		elif unlisted:
			checks[row] = PatchCheck(row, 'conflict', found, 'directory holds entries the patch does not delete')
		else:
			checks[row] = PatchCheck(row, 'apply', found, '')
	for row in rows:
		if row.op == 'D':
			continue
		found = '-' if _under_removed(row.path, removed_names, target_root, case_insensitive) else states[paths[row.path]]
		if row.op == 'A':
			if found == '-':
				checks[row] = PatchCheck(row, 'apply', found, '')
			elif same(found, row.new):
				checks[row] = PatchCheck(row, 'skip', found, 'already in new state')
			else:
				checks[row] = PatchCheck(row, 'conflict', found, 'already exists on target')
		elif same(found, row.old):
			checks[row] = PatchCheck(row, 'apply', found, '')
		elif same(found, row.new):
			checks[row] = PatchCheck(row, 'skip', found, 'already in new state')
		else:
			checks[row] = PatchCheck(row, 'conflict', found, 'missing on target' if found == '-' else 'changed on target')
	return [checks[row] for row in rows]

def _validate_patch_rows(rows):
	"""Reject rows whose op, states and key shape disagree, or that nest under a symlink the patch creates."""
	symlinks = set()
	for row in rows:
		old, new = row.old, row.new
		where = f'{row.op} {row.path!r}'
		if _is_reserved_key(row.path):
			raise RuntimeError(f'Patch format error: row {where} uses the reserved name {DIFF_DIR_NAME}')
		unset = ('-', '?')
		if row.op == 'A':
			ok = old == '-' and new not in unset
		elif row.op == 'D':
			ok = new == '-' and old not in unset
		elif row.op == 'M':
			ok = old not in unset and new not in unset and old[0] == new[0]
		else:
			ok = False
		if not ok:
			raise RuntimeError(f'Patch format error: row {where} has inconsistent states ({old} -> {new})')
		if row.path == './' and not (row.op == 'M' and old.startswith('d:') and new.startswith('d:')):
			raise RuntimeError(f'Patch format error: row {where} may only modify the root directory metadata')
		for state in (old, new):
			if state != '-' and row.path.endswith('/') != state.startswith('d:'):
				raise RuntimeError(f'Patch format error: row {where} has a state of the wrong type for its key')
		if row.op in ('A', 'M') and new.startswith('l:'):
			symlinks.add(row.path)
	for row in rows:
		if row.op == 'D':
			continue
		for parent in _parent_keys(row.path):
			if parent.rstrip('/') in symlinks:
				raise RuntimeError(f'Patch format error: row {row.op} {row.path!r} lies under symlink {parent.rstrip("/")!r} created by the same patch')

def _patch_file(volume_root, name, shown=None):
	"""The path of one of a patch's own files (the manifest, a change list, the disk table) on a volume: a regular file inside
	the volume, as a payload is (_payload_source). Anything else, a link or a FIFO included, is not read. shown: the volume's
	name in the message."""
	path = os.path.join(volume_root, DIFF_DIR_NAME, name)
	if not (_inside_root(os.path.realpath(volume_root), path) and _holds_type(path, 'f:')):
		raise RuntimeError(f'Incomplete patch: {shown or volume_root} has no {DIFF_DIR_NAME}/{name}')
	return path

def _load_patch(volume_roots, volume_names=None):
	"""Read and cross-check every volume's manifest.

	Returns (meta of volume 1, [(section name, payload dir, rows)], volume roots ordered by
	volume number). volume_names (image paths, parallel to volume_roots) only improve error messages.
	"""
	names = list(volume_names) if volume_names else [str(root) for root in volume_roots]
	metas = []
	for volume_root, name in zip(volume_roots, names):
		metas.append(read_manifest(_patch_file(volume_root, 'manifest', name)))
	for name, meta in zip(names, metas):
		if not meta.get('patch_id'):
			raise RuntimeError(f'Incomplete patch: {name} has no patch_id')
	patch_ids = sorted({meta['patch_id'] for meta in metas})
	if len(patch_ids) != 1:
		raise RuntimeError(f'Incomplete patch: volumes belong to different patches ({", ".join(patch_ids)})')
	by_number = {}
	total = None
	for volume_root, name, meta in zip(volume_roots, names, metas):
		number, _, count = str(meta.get('volume', '')).partition('/')
		try:
			number, count = int(number), int(count)
			if count < 1 or not 1 <= number <= count:
				raise ValueError
		except ValueError:
			raise RuntimeError(f'Patch format error: {name} has a bad volume field {meta.get("volume")!r}')
		if total is None:
			total = count
		elif count != total:
			raise RuntimeError(f'Incomplete patch: volumes disagree on the volume count ({total} vs {count})')
		by_number[number] = (volume_root, name, meta)
	missing = [number for number in range(1, total + 1) if number not in by_number]
	if missing:
		if 1 in by_number:
			expected = ', '.join(_split_dest_image_name(by_number[1][1], number - 1) for number in missing)
		else:
			expected = ', '.join(f'volume {number}' for number in missing)
		raise RuntimeError(f'Incomplete patch: missing volume(s) {expected} of {total}')
	ordered = [by_number[number] for number in range(1, total + 1)]
	meta = ordered[0][2]
	sections = []
	for name, payload_dir, changes_file in meta['sections']:
		rows = read_changes(_patch_file(ordered[0][0], changes_file, ordered[0][1]), _wrote_utf8_names(meta))
		_validate_patch_rows(rows)
		sections.append((name, payload_dir, rows))
	return meta, sections, [os.path.realpath(entry[0]) for entry in ordered]

def load_patch_volumes(volume_roots, volume_names=None):
	"""Single-filesystem patch: (meta, rows, volume roots ordered by volume number)."""
	meta, sections, ordered = _load_patch(volume_roots, volume_names)
	if meta.get('layout') == 'disk' or meta['sections'] != [('root', '.', 'changes.tsv')]:
		raise RuntimeError(f"Patch format error: unsupported sections {meta['sections']}; disk patches apply to a whole disk (-siff PATCH -d DISK)")
	return meta, sections[0][2], ordered

def _section_volume_roots(volume_roots, payload_dir):
	"""Where a section's payload lives on each volume.

	A volume whose section directory is a symlink (or sits behind one) is left out, so the
	payload containment root can never move outside the patch volume.
	"""
	if payload_dir == '.':
		return list(volume_roots)
	return [os.path.join(volume_root, payload_dir) for volume_root in volume_roots
		if os.path.realpath(os.path.join(volume_root, payload_dir)) == os.path.join(os.path.realpath(volume_root), payload_dir)]

def _conflict_lines(checks, prefix=''):
	"""(detail, short) text per conflicting check, as printed in the conflict list and the forcing warnings."""
	lines = []
	for check in checks:
		expected = '-' if check.row.op == 'A' else check.row.old
		lines.append((f"{prefix}{check.row.op} {check.row.path!r}: {check.reason} (expected {expected}, found {check.found})",
			f"{prefix}{check.row.op} {check.row.path}: {check.reason}"))
	return lines

def _resolve_conflict_lines(lines, force):
	"""Print conflicts, then prompt (default abort), abort without a tty, or force with warnings."""
	print(f"{len(lines)} path(s) on the target differ from the state this patch expects:")
	for detail, _ in lines:
		# The states can hold link targets with undecodable bytes; stdout may be strict UTF-8.
		print(f"  {_printable_path(detail)}")
	if not force:
		if not sys.stdin.isatty():
			raise RuntimeError(f'Patch conflict: {len(lines)} conflicting path(s) and stdin is not a tty; nothing applied (use -fa to force)')
		answer = multiCMD.input_with_timeout_and_countdown(60, 'Apply anyway? [y/N]')
		if (answer or '').strip().lower() not in ('y', 'yes'):
			raise RuntimeError(f'Patch conflict: {len(lines)} conflicting path(s); nothing applied')
	for _, short in lines:
		print(f"Warning: forcing {_printable_path(short)}", file=sys.stderr)

def _lies_in(root, real):
	"""True when real (a real path) is the directory root (a real path too) or lies in it."""
	return (real + os.sep).startswith(root.rstrip(os.sep) + os.sep)

def _inside_root(root, path):
	"""True when path's parent directory resolves inside root (no symlinked escape). root is a real path, resolved once, before
	the apply looks at anything (apply_patch_tree, _load_patch): the directory every later look is about."""
	return _lies_in(root, os.path.realpath(os.path.dirname(path)))

def _payload_source(volume_roots, row):
	"""Path of row's payload in the first volume holding a safe copy, else None.

	Safe means inside its volume root (no symlinked parent), a regular non-symlink file
	of the recorded size.
	"""
	size = decode_state(row.new)['size']
	for volume_root in volume_roots:
		source = _key_path(volume_root, row.path)
		try:
			info = os.lstat(source)
		except OSError:
			continue
		if stat.S_ISREG(info.st_mode) and info.st_size == size and _inside_root(volume_root, source):
			return source
	return None

_TEMP_PREFIX = '.hpcp_tmp_'

def _temp_sibling(dest):
	"""A fresh temporary name in dest's directory (no basename in it, so NAME_MAX cannot overflow)."""
	return os.path.join(os.path.dirname(dest), _TEMP_PREFIX + uuid.uuid4().hex[:16])

def _unsafe_parent(target_root, dest):
	"""Why dest must not be written right now, or None.

	Writes follow the rule deletions follow (_inside_root): dest's parent must be a directory
	whose real path lies inside target_root. A symlinked ancestor that resolves inside the
	target is followed; one that leads outside it is refused.
	"""
	if not _inside_root(target_root, dest):
		return f'resolves outside {target_root}'
	parent = os.path.dirname(dest)
	if not os.path.isdir(parent):
		return f'{parent} is not a directory'
	return None

def _names_removed_first(rows, target_root):
	"""Names (keys without the trailing '/') that rows remove before anything is written below them:
	a D row's, or a directory row's over a non-directory (a symlink, say) on the target."""
	replaced = {row.path.rstrip('/') for row in rows if row.op == 'D'}
	for row in rows:
		if row.op != 'D' and row.new.startswith('d:') and row.path != './':
			path = _key_path(target_root, row.path)
			if os.path.lexists(path) and (os.path.islink(path) or not os.path.isdir(path)):
				replaced.add(row.path.rstrip('/'))
	return replaced

def _rows_escaping_target(rows, target_root):
	"""Rows whose parent exists now (a dangling symlink counts) and resolves outside target_root.

	D rows are judged against the target as it is. An A or M row below a name the patch
	first removes (a D row, or a directory row over a non-directory) is left to the
	write-time check, like a row whose parent does not exist yet: by then that name is a
	new directory, not the symlink it is now.
	"""
	replaced = _names_removed_first(rows, target_root)
	escaping = []
	for row in rows:
		if row.path == './':
			continue
		if row.op != 'D' and any(key.rstrip('/') in replaced for key in _parent_keys(row.path)):
			continue
		path = _key_path(target_root, row.path)
		# lexists: a dangling symlink parent that points outside is refused too.
		if os.path.lexists(os.path.dirname(path)) and not _inside_root(target_root, path):
			escaping.append(row)
	return escaping

def _discard_temp(path, base=None):
	"""Remove a temporary entry that was not renamed into place; a missing one is fine. base: the door's result for its
	directory (_cp_beside), which it is removed from."""
	try:
		if base is None:
			os.unlink(path)
		else:
			os.unlink(*_at(base, os.path.basename(path)), **_fd_of(base))
	except FileNotFoundError:
		pass
	except OSError as e:
		_line(f"Warning: cannot remove temporary file {path}: {e}\n")

def _fat_ioctl_numbers(machine=None):
	"""(FAT_IOCTL_GET_ATTRIBUTES, FAT_IOCTL_SET_ATTRIBUTES) for machine (os.uname()'s by default, read at import:
	platform.machine() runs `uname -p` there on Python 3.6 to 3.8, and the import runs no subprocess):
	_IOR('r', 0x10, __u32) and _IOW('r', 0x11, __u32). alpha, mips, powerpc and sparc put _IOC_READ (2) and
	_IOC_WRITE (4) at bit 29, and parisc swaps the generic read and write bits: on all of them the two numbers come
	out the other way round."""
	if machine is None:
		machine = os.uname().machine if hasattr(os, 'uname') else platform.machine()
	machine = machine.lower()
	if machine.startswith(('alpha', 'mips', 'ppc', 'powerpc', 'sparc', 'parisc')):
		return 0x40047210, 0x80047211
	return 0x80047210, 0x40047211

_FAT_IOCTL_GET_ATTRIBUTES, _FAT_IOCTL_SET_ATTRIBUTES = _fat_ioctl_numbers()
# Read-only, hidden, system and archive: the attribute bits a regular file carries.
_FAT_FILE_ATTRIBUTES = 0x27

def _fat_attributes(path, dir_fd=None):
	"""The FAT attribute bits of an existing file on vfat / msdos, else None (missing file, not a regular
	file, another filesystem, or a platform without fcntl). dir_fd: path is a name in that directory (the door's, _at)."""
	try:
		import fcntl
		if not stat.S_ISREG(os.lstat(path, dir_fd=dir_fd).st_mode):
			return None
		fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0), dir_fd=dir_fd)
	except (ImportError, OSError):
		return None
	try:
		return struct.unpack('I', fcntl.ioctl(fd, _FAT_IOCTL_GET_ATTRIBUTES, b'\0' * 4))[0] & _FAT_FILE_ATTRIBUTES
	except OSError:
		return None
	finally:
		os.close(fd)

def _set_fat_attributes(path, attributes, key, dir_fd=None):
	"""Set path's FAT attribute bits; a failure is a warning, never an error. dir_fd: as _fat_attributes."""
	try:
		import fcntl
		if not stat.S_ISREG(os.lstat(path, dir_fd=dir_fd).st_mode):
			return
		fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0), dir_fd=dir_fd)
		try:
			fcntl.ioctl(fd, _FAT_IOCTL_SET_ATTRIBUTES, struct.pack('I', attributes))
		finally:
			os.close(fd)
	except (ImportError, OSError) as e:
		_line(f'Warning: cannot keep the FAT attributes of {key}: {e}\n')

def _finish_replace(job, target_root, wait, metadata=True):
	"""Wait for one temporary copy, check it, and rename it over its destination.

	The temporary file is created in the live directory, so it inherits that directory's
	default ACL as an access ACL, which cp -af keeps when the payload has none. Portable
	xattrs the payload lacks are removed from it before the rename (cp -af already set the
	payload's mode, and with it the ACL mask, so the group bits stay right). On a content-only target
	(metadata False) an existing FAT file's attribute bits are kept. Any failure is reported as 'Copy failed' and leaves the destination untouched; the
	temporary file never outlives this call. The temporary file is written to disk here, in the parent's loop, one at a time:
	measured against the workers fsyncing their own files, which came out slower on EL7 (ext4 and XFS, two workers).
	"""
	row, source, dest, tmp = job
	try:
		wait()
		size = decode_state(row.new)['size']
		info = os.lstat(tmp)
		if not stat.S_ISREG(info.st_mode) or info.st_size != size:
			raise RuntimeError(f'copied {info.st_size} bytes, expected {size}')
		if metadata:
			_remove_stale_xattrs(source, tmp)
		reason = _unsafe_parent(target_root, dest)
		if reason:
			raise RuntimeError(reason)
		# A FAT file keeps its read-only / hidden / system bits: the replacement would otherwise get the defaults.
		attributes = None if metadata else _fat_attributes(dest)
		_fsync_file(tmp)  # renamed unsynced, a power cut can leave dest empty (_fsync_file)
		os.replace(tmp, dest)
		if attributes is not None and attributes != _fat_attributes(dest):
			_set_fat_attributes(dest, attributes, row.path)
	except Exception as e:
		eprint(f'Copy failed: {row.path}: {e}')
	finally:
		_discard_temp(tmp)

def _copy_content(src_path, dest_paths, full_hash=False, verbose=False):
	"""copy_file for a target without POSIX metadata (FAT, exFAT, NTFS): the bytes and the
	times only; mode and owner come from the target's mount options. Raises on failure."""
	st = os.stat(src_path)
	for dest in dest_paths:
		shutil.copyfile(src_path, dest)
		os.utime(dest, ns=(st.st_atime_ns, st.st_mtime_ns))

def _replace_files(files, target_root, max_workers=1, verbose=False, full_hash=False, metadata=True):
	"""Copy each (row, source, dest) to a temporary sibling of dest, then rename it over dest.

	copy_file (cp -af) preserves mode, owner, times and xattrs; _finish_replace strips what
	the temporary file inherited from its directory (a default ACL). With metadata False only
	the content and times are copied (_copy_content). Copies run on a process
	pool, or serially when max_workers <= 1. A running process keeps the old inode, an
	interruption leaves dest fully old or fully new, and hard links to the old file are broken.
	"""
	copy = copy_file if metadata else _copy_content
	jobs = []
	for row, source, dest in files:
		reason = _unsafe_parent(target_root, dest)
		if reason:
			eprint(f'Copy failed: {row.path}: {reason}; skipped')
			continue
		jobs.append((row, source, dest, _temp_sibling(dest)))
	if not jobs:
		return
	print(f"Copying {len(jobs)} file(s) with {max(1, max_workers)} worker(s)")
	if max_workers <= 1 or len(jobs) == 1:
		for job in jobs:
			row, source, dest, tmp = job
			_finish_replace(job, target_root,
				functools.partial(_call_raising_recorded_failures, copy, source, [tmp], full_hash, verbose), metadata)
		return
	futures = {}
	try:
		with _pool(max_workers) as executor:
			for row, source, dest, tmp in jobs:
				futures[_submit_task(executor, copy, source, [tmp], full_hash, verbose)] = (row, source, dest, tmp)
			while futures:
				for future in _wait(futures, executor):
					_finish_replace(futures.pop(future), target_root, functools.partial(_raise_task_failures, future), metadata)
	finally:
		# A stop or a failure: the pool's exit has waited for its workers, so a temporary copy one of them made and this loop
		# did not rename is discarded here (as _finish_replace discards its own).
		for row, source, dest, tmp in futures.values():
			_discard_temp(tmp)

def _replace_with_symlink(row, link_target, dest, target_root):
	"""Create the symlink at a temporary sibling of dest and rename it over dest."""
	tmp = None
	try:
		reason = _unsafe_parent(target_root, dest)
		if reason:
			raise RuntimeError(reason)
		tmp = _temp_sibling(dest)
		os.symlink(link_target, tmp)
		reason = _unsafe_parent(target_root, dest)
		if reason:
			raise RuntimeError(reason)
		os.replace(tmp, dest)
	except (OSError, RuntimeError) as e:
		eprint(f'Failed to create symbolic link: {row.path}: {e}')
	finally:
		if tmp:
			_discard_temp(tmp)

def _holds_type(path, state):
	"""True when path exists (its last component not followed) with the entry type of state: 'd:', 'f:' or 'l:'."""
	try:
		mode = os.lstat(path).st_mode
	except OSError:
		return False
	return {'d': stat.S_ISDIR, 'f': stat.S_ISREG, 'l': stat.S_ISLNK}[state[0]](mode)

def _entry_identity(path):
	"""(st_dev, st_ino, file type) of path, its last component not followed; None when it is missing."""
	try:
		info = os.lstat(path)
	except OSError:
		return None
	return (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode))

def _identities(target_root, rows):
	"""{row: _entry_identity of its path} for the A / M rows among rows."""
	return {row: _entry_identity(_key_path(target_root, row.path)) for row in rows if row.op != 'D'}

def _entry_snapshots(target_root, rows, metadata=True, max_workers=1):
	"""{row: (_entry_identity of its path, its state for a directory row, else None)} for the A / M rows among rows.
	A directory is written in place, keeping its inode, so only its state (read without hashing; xattrs when
	metadata) shows a change."""
	directories = {row: _key_path(target_root, row.path) for row in rows if row.op != 'D' and row.new.startswith('d:')}
	states = _states_for_paths(set(directories.values()), read_xattrs=metadata, max_workers=max_workers) if directories else {}
	return {row: (identity, states.get(directories.get(row))) for row, identity in _identities(target_root, rows).items()}

def _same_entry(path, others):
	"""True when path and one of others are one entry: same st_dev and st_ino (last components not followed)."""
	try:
		info = os.lstat(path)
	except OSError:
		return False
	for other in others:
		if other == path:
			continue
		try:
			found = os.lstat(other)
		except OSError:
			continue
		if (found.st_dev, found.st_ino) == (info.st_dev, info.st_ino):
			return True
	return False

def _mounts_below(path, mount_points):
	"""The mount points at or below path's real path, relative to it ('.' for path itself), sorted."""
	real = os.path.realpath(path)
	inside = real.rstrip(os.sep) + os.sep
	return sorted(os.path.relpath(point, real) for point in mount_points if point == real or point.startswith(inside))

# Whether the platform has the descriptor-relative calls the delete walk needs (as shutil.rmtree checks).
_DIR_FD_WALK = (os.open in os.supports_dir_fd and os.listdir in os.supports_fd and os.stat in os.supports_dir_fd
	and os.stat in os.supports_follow_symlinks and os.unlink in os.supports_dir_fd and os.rmdir in os.supports_dir_fd and hasattr(os, 'O_NOFOLLOW'))

def _descend(fd, parts, flags):
	"""Open each of parts in turn, the first below descriptor fd, each with flags (O_NOFOLLOW | O_DIRECTORY): a component
	that is a symlink or no directory raises OSError (ELOOP, ENOTDIR). Takes fd over (closed); returns the last one."""
	try:
		for part in parts:
			next_fd = os.open(part, flags, dir_fd=fd)
			os.close(fd)
			fd = next_fd
	except BaseException:
		os.close(fd)
		raise
	return fd

def _open_below(root_real, rel, flags):
	"""A descriptor of root_real/rel reached one component at a time from a descriptor of root_real (_descend)."""
	fd = os.open(root_real, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_CLOEXEC', 0))
	return _descend(fd, [] if rel in ('', '.') else rel.split(os.sep), flags)

def _remove_tree_around_mounts(path, mount_points=None, target_root=None):
	"""Remove the directory tree at path as shutil.rmtree would, without entering a mount.

	An entry that is a mount point in mountinfo (any entry: bind mounts and hidden mounts too), or a directory whose
	st_dev differs from path's (a mount made after mountinfo was read, or a btrfs subvolume), is left in place with
	everything below it, and so are the directories above it; path itself too when it is a mount point in mountinfo or
	its st_dev differs from its parent's. Symlinks are unlinked, never
	followed, and that holds for path itself: only its parent is resolved, so a path that is a symlink (or not a
	directory) removes nothing and returns an error. The walk is iterative and keeps going after an error. Returns (the entries left in place as mount
	points, relative to path; the errors met, as text).

	The walk is _remove_tree_fd's, by directory descriptors as shutil.rmtree does: every directory is opened with
	O_NOFOLLOW relative to its parent (path itself included) and checked against the lstat taken before descending, and
	entries are read and removed relative to the descriptor, so a directory swapped for a symlink during the walk is
	refused, never followed (this runs as root on trees other users may write to). The apply runs only on Linux, which
	has every descriptor function this needs.

	target_root: the tree the removal must stay in (the apply's target, a real path resolved before the apply looked at anything; '/' when None). The top's parent is resolved once and must lie inside it; it is then reached from / one component at a time with O_NOFOLLOW, and the top is examined, entered and removed relative to its parent's descriptor. A directory above the top, the target itself and those above it included, swapped for a symlink after the apply checked the path therefore refuses the removal instead of acting outside the target (this runs as root on trees other users may write to).
	"""
	if mount_points is None:
		mount_points = {entry['mount_point'] for entry in _mountinfo_entries()}
	# The parent is resolved once, the last component never: a symlink there must not be followed to its target.
	stripped = path.rstrip(os.sep) or os.sep
	name = os.path.basename(stripped)
	if name in ('', os.curdir, os.pardir):
		return [], ['.: refusing to remove . or .. or a filesystem root']
	target_root = target_root or os.sep
	parent_real = os.path.realpath(os.path.dirname(stripped))
	top = os.path.join(parent_real, name)
	if not _lies_in(target_root, parent_real):
		return [], [f'..: resolves outside {target_root}; not removed']
	try:
		parent_fd = _open_below(os.sep, os.path.relpath(parent_real, os.sep), _PARENT_FLAGS | _O_NOFOLLOW)
	except FileNotFoundError:
		return [], []
	except OSError as e:
		return [], [f'..: {e.strerror} (a directory above it changed while it was being removed); not removed']
	try:
		try:
			top_info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
		except FileNotFoundError:
			return [], []
		except OSError as e:
			return [], [f'.: {e.strerror}']
		if not stat.S_ISDIR(top_info.st_mode):
			return [], ['.: not a directory (a symlink?)']
		top_dev = top_info.st_dev
		if top in mount_points:
			return ['.'], []
		# A mount made on path itself after mountinfo was read (or a btrfs subvolume) is on another device than its parent.
		if os.fstat(parent_fd).st_dev != top_dev:
			return ['.'], []
		_, left, failures = _remove_tree_fd(top, top_info, remove_files=True, parent_fd=parent_fd, mounts=(mount_points, top_dev))
		return (sorted(os.path.relpath(path, top) for path in left),
			[f'{os.path.relpath(path, top)}: {e.strerror}' for path, e in failures])
	finally:
		os.close(parent_fd)

def _apply_rows(rows, volume_roots, target_root, max_workers=1, verbose=False, full_hash=False, forced_rows=(), metadata=True,
		skipped=()):
	"""Carry out checked rows: deletions, then directories, files, symlinks, directory metadata.

	Containment of every target path is re-checked immediately before each write, and the
	target root itself is never removed. A directory is removed with rmdir, so an entry that
	appeared after the check survives (and verify reports the row); only a row in
	forced_rows (a conflict the user forced) may remove a whole tree, and that removal never enters a mount (see
	_remove_tree_around_mounts): a tree holding a mount point is left in place and fails verify. Files and symlinks are
	built at a temporary sibling and renamed over the target (see _replace_files), so an
	existing file or symlink is never removed before its replacement exists. Only an entry
	a rename cannot replace is removed first: a directory where a file or symlink goes, or
	a file or symlink where a directory goes.
	skipped: the A / M rows check_patch_target found already done. When the removals took anything
	away, each one whose target is now missing or of another type (a delete that reached it through a
	name differing only by case, or through a symlinked directory) is written again like any row.
	Returns (those restored rows, the keys whose entries the removals took away).
	With metadata False (a FAT / exFAT / NTFS target) only content and file times are
	written: no mode, owner, xattrs or directory metadata (new directories get the target's
	default mode).
	"""
	root_norm = os.path.normpath(target_root)
	forced_rows = set(forced_rows)
	removed = []

	def guarded(row, removing=False):
		"""Target path for row, or None (with an error) when it must not be touched."""
		path = _key_path(target_root, row.path)
		if removing and os.path.normpath(path) == root_norm:
			eprint(f'Patch format error: {row.path} would remove the target root; skipped')
			return None
		if row.path != './' and not _inside_root(target_root, path):
			eprint(f'Patch format error: {row.path} resolves outside {target_root}; skipped')
			return None
		return path

	def is_real_dir(path):
		return os.path.isdir(path) and not os.path.islink(path)

	def remove(row):
		"""Unlink row's target, rmdir it, or (forced rows only) remove its whole tree, never entering a mount."""
		path = guarded(row, removing=True)
		if path is None:
			return
		directory = is_real_dir(path)
		try:
			if directory and row in forced_rows:
				# Recorded before the walk: one that stops partway may already have removed entries, so the
				# repair step must still check the skipped rows.
				removed.append(row.path)
				kept, errors = _remove_tree_around_mounts(path, target_root=target_root)
				for error in errors:
					eprint(f'Remove directory failed: {row.path}: {error}')
				if kept:
					eprint(f"Remove directory failed: {row.path}: {', '.join(kept[:3])}{' ...' if len(kept) > 3 else ''} "
						'is a mount point or another filesystem (a btrfs subvolume, say); left in place with the directories above it')
				return
			elif directory:
				os.rmdir(path)
			else:
				os.unlink(path)
			removed.append(row.path)
		except FileNotFoundError:
			pass
		except OSError as e:
			eprint(f"Remove {'directory' if directory else 'file'} failed: {row.path}: {e}")

	def remove_other_type(row):
		"""Remove what a rename cannot replace: a directory where a file or symlink goes, or the reverse."""
		if row.path == './':
			return
		path = guarded(row)
		if path is not None and os.path.lexists(path) and row.new.startswith('d:') != is_real_dir(path):
			remove(row)

	def sync_dir(row):
		"""Copy volume 1's directory metadata onto the target directory, with containment checks."""
		path = guarded(row)
		if path is None:
			return
		if row.path != './' and not is_real_dir(path):
			eprint(f'Patch format error: {row.path} is not a real directory on the target; metadata skipped')
			return
		source = _key_path(volume_roots[0], row.path)
		if row.path != './' and (not is_real_dir(source) or not _inside_root(volume_roots[0], source)):
			eprint(f'Patch format error: directory metadata source for {row.path} is not a real directory in volume 1; skipped')
			return
		# The directory is held: its parent's real path is taken once, and it is opened from / through no link, its own name
		# included; its owner, mode, xattrs and times go through that descriptor (this runs as root on trees other users may
		# write to).
		real = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
		if not _lies_in(target_root, real):
			eprint(f'Patch format error: {row.path} resolves outside {target_root}; metadata skipped')
			return
		try:
			held = _open_below(os.sep, os.path.relpath(real, os.sep), (_HOLD_PATH_FLAGS if _PATH_FDS else _HOLD_READ_FLAGS) | _O_NOFOLLOW)
			try:
				mode, atime_ns, mtime_ns = _start_directory(source, path, os.stat(source), held)[2:5]
				directory = _held_directory(held, path)
				os.chmod(directory, mode)  # the exact one: _start_directory leaves a non-root owner rwx
				os.utime(directory, ns=(atime_ns, mtime_ns))
			finally:
				os.close(held)
		except OSError as e:
			eprint(f'Copy failed: {row.path}: {e}')

	deletes = [row for row in rows if row.op == 'D']
	payload = [row for row in rows if row.op in ('A', 'M')]
	# Non-directories first, then directories deepest first.
	for row in sorted(deletes, key=lambda r: (r.path.endswith('/'), -_key_depth(r.path))):
		remove(row)
	for row in payload:
		remove_other_type(row)
	restored = []
	if removed:
		restored = [row for row in skipped if row.op != 'D' and row.path != './'
			and not _holds_type(_key_path(target_root, row.path), row.new)]
		for row in restored:
			remove_other_type(row)
		if restored:
			print(f"Restoring {len(restored)} entr{'y' if len(restored) == 1 else 'ies'} skipped as already done that a removal "
				f"took away, e.g. {_printable_path(restored[0].path)}")
		payload = payload + restored
	dir_rows = []
	for row in sorted((r for r in payload if r.new.startswith('d:')), key=lambda r: _key_depth(r.path)):
		path = guarded(row)
		if path is None:
			continue
		try:
			# 0700 until sync_dir sets the payload's metadata; a content-only target keeps its default mode.
			_makedirs(path, mode=0o700 if metadata else 0o777, exist_ok=True)
		except OSError as e:
			eprint(f'Copy failed: {row.path}: {e}')
			continue
		dir_rows.append(row)
	files = []
	for row in payload:
		if not row.new.startswith('f:'):
			continue
		path = guarded(row)
		if path is None:
			continue
		source = _payload_source(volume_roots, row)
		if source is None:
			eprint(f'Incomplete patch: payload for {row.path} is missing or unsafe in every volume')
			continue
		files.append((row, source, path))
	_replace_files(files, target_root, max_workers, verbose, full_hash, metadata)
	for row in payload:
		if not row.new.startswith('l:') or row.path == './':
			continue
		path = guarded(row, removing=True)
		if path is not None:
			_replace_with_symlink(row, decode_state(row.new)['target'], path, target_root)
	if metadata:
		for row in sorted(dir_rows, key=lambda r: _key_depth(r.path), reverse=True):
			sync_dir(row)
	return restored, removed

def _verify_rows(rows, target_root, compare_hash=True, full_hash=False, max_workers=1, metadata=True, written_rows=(),
		passed=None, tz_tolerant=False):
	"""Re-read every applied path and compare with its final expected state (content only with
	metadata False); returns the failure count.

	A D row below a directory that is gone passes (_rows_below_what_is_gone).
	A D row whose path still exists passes when an A / M row's name differs from it only by case
	(_fold_name) and both paths are one entry (same st_dev / st_ino): a case-only rename on a
	case-insensitive target, whether or not hpcp recognised the filesystem as one. written_rows: more
	rows that count for these two, not verified themselves. passed: a list that receives the rows that pass.
	Marked rows are read hashed in full with compare_hash (see check_patch_target); tz_tolerant: a FAT section.
	"""
	final = {}
	for row in sort_change_rows(rows):
		# D sorts before A, so for a D + A pair on one name the A row decides the final state.
		final[row.path.rstrip('/')] = row
	for row in _rows_below_what_is_gone(list(rows) + list(written_rows), target_root):
		if final.get(row.path.rstrip('/')) == row:
			del final[row.path.rstrip('/')]
			if passed is not None:
				passed.append(row)
	paths = {name: _key_path(target_root, row.path) for name, row in final.items()}
	marked = {paths[name] for name, row in final.items() if _full_marked(row.old) or _full_marked(row.new)} if compare_hash else set()
	states = _states_for_paths(set(paths.values()), full_hash=full_hash, read_xattrs=metadata, max_workers=max_workers, marked=marked)
	written = {}
	for name, row in final.items():
		if row.op != 'D':
			written.setdefault(_fold_name(name), []).append(paths[name])
	for row in written_rows:
		if row.op != 'D':
			written.setdefault(_fold_name(row.path.rstrip('/')), []).append(_key_path(target_root, row.path))
	failed = 0
	for name, row in final.items():
		expected = '-' if row.op == 'D' else row.new
		found = states[paths[name]]
		ok = found == '-' if expected == '-' else states_equal(found, expected, compare_hash, metadata, full_hash, tz_tolerant)
		if not ok and expected == '-' and _same_entry(paths[name], written.get(_fold_name(name), ())):
			ok = True
		if not ok:
			failed += 1
			eprint(f'Patch verify error: {row.op} {row.path}: expected {expected}, found {found}')
		elif passed is not None:
			passed.append(row)
	return failed

# metadata False: a content-only section (see states_equal). case_insensitive: the target looks names
# up case-insensitively (FAT, exFAT, HFS+ but not HFSX; see _has_case_insensitive_names). skipped_identities:
# {row: _entry_identity} of the A / M rows planned as skipped, recorded while planning (see _apply_section).
# tz_tolerant: a FAT section (see states_equal).
SectionPlan = namedtuple('SectionPlan', 'name volume_roots target_root rows checks metadata case_insensitive skipped_identities tz_tolerant')

@contextlib.contextmanager
def _patch_hash_settings(meta):
	"""Use the patch's hash size while checking and verifying; yields (compare_hash, full_hash)."""
	global HASH_SIZE
	compare_hash = meta.get('hash_algo') == _hash_algo_name()
	if not compare_hash:
		print(f"Warning: patch was hashed with {meta.get('hash_algo')}, this system uses {_hash_algo_name()}; hashes and xattr digests are not compared", file=sys.stderr)
	full_hash = meta.get('full_hash') == '1'
	try:
		patch_hash_size = int(meta.get('hash_size', HASH_SIZE))
	except ValueError:
		raise RuntimeError(f"Patch format error: bad hash_size {meta.get('hash_size')!r}")
	saved_hash_size = HASH_SIZE
	HASH_SIZE = patch_hash_size
	try:
		yield compare_hash, full_hash
	finally:
		HASH_SIZE = saved_hash_size

def _plan_section(name, rows, volume_roots, target_root, compare_hash, full_hash, max_workers, metadata=True, case_insensitive=False, tz_tolerant=False):
	"""Check one section's rows against target_root; nothing changes. The entries of the rows found already done are
	recorded, so a later write that reaches one of them (through a symlinked directory, or a name differing only by
	case) is seen."""
	checks = check_patch_target(rows, target_root, compare_hash, full_hash, max_workers, metadata, case_insensitive,
		tz_tolerant=tz_tolerant)
	skipped = [check.row for check in checks if check.action == 'skip' and check.row.op != 'D']
	return SectionPlan(name, list(volume_roots), target_root, rows, checks, metadata, case_insensitive,
		_identities(target_root, skipped), tz_tolerant)

def _section_conflicts(plan):
	return [check for check in plan.checks if check.action == 'conflict']

def _section_todo(plan):
	return [check.row for check in plan.checks if check.action != 'skip']

def _resolve_section_conflicts(plans, force, extra_lines=()):
	"""One conflict list and one prompt for every section (and extra lines such as raw areas).

	Before them, a note for each conflicting row whose forced removal of a directory would stop at a mount below it
	(see _remove_tree_around_mounts), so the user sees it before confirming.
	"""
	lines = []
	mount_points = None
	for plan in plans:
		conflicts = _section_conflicts(plan)
		where = '' if plan.name == 'root' else f'[{plan.name}] '
		lines += _conflict_lines(conflicts, where)
		for check in conflicts:
			row = check.row
			if not check.found.startswith('d:') or (row.op != 'D' and row.new.startswith('d:')):
				continue
			if mount_points is None:
				mount_points = {entry['mount_point'] for entry in _mountinfo_entries()}
			below = _mounts_below(_key_path(plan.target_root, row.path), mount_points)
			if below:
				first = os.path.normpath(os.path.join(row.path.rstrip('/'), below[0]))
				more = f' (and {len(below) - 1} more)' if len(below) > 1 else ''
				print(_printable_path(f'Note: forced removal of {where}{row.path} stops at the mount at {first}{more}; that row will fail verify'))
	lines += list(extra_lines)
	if lines:
		_resolve_conflict_lines(lines, force)

def _preflight_section(plan):
	"""Refusals -fa cannot override, raised before anything changes."""
	todo = _section_todo(plan)
	if plan.rows and not plan.volume_roots:
		# The section's payload directory is a symlink on every volume (_section_volume_roots): a damaged or crafted patch.
		# Refused even when every row is already done: a later restore (_restore_across_sections) needs the payload too.
		raise RuntimeError(f'Incomplete patch: no usable payload directory for section {plan.name} (a symlink on every volume); nothing applied')
	# Not forceable: the deletes would run and the writes be refused, leaving the patch half applied.
	escaping = _rows_escaping_target(todo, plan.target_root)
	if escaping:
		for row in escaping:
			print(f"  {row.op} {row.path!r}: resolves outside {plan.target_root} through a symlink")
		raise RuntimeError(f'Patch conflict: {len(escaping)} path(s) resolve outside the target through symlinks, e.g. {escaping[0].path}; nothing applied')
	unsafe = [row for row in todo if row.op in ('A', 'M') and row.new.startswith('f:') and _payload_source(plan.volume_roots, row) is None]
	if unsafe:
		raise RuntimeError(f'Incomplete patch: payload missing or unsafe for {len(unsafe)} file(s), e.g. {unsafe[0].path}; nothing applied')

def _apply_section(plan, max_workers, verbose, full_hash, compare_hash, outcome=None):
	"""Apply a checked section and verify it (with the rows the repair step restored); returns its summary.

	When the section writes anything, verify also covers each skipped A / M row its own writes changed: the row's
	_entry_snapshots (its entry, and a directory's state, since a directory changed in place keeps its inode) differ
	from a snapshot taken right before the writes (another row's write reached it through a symlinked directory, or
	through a name differing only by case on a case-insensitive filesystem, recognised or not). Such a contradictory
	patch then fails loudly. What an earlier section did to a skipped row (all sections are planned before any runs) is
	not this section's failure: the row keeps planning's entry (plan.skipped_identities), and _restore_across_sections
	and _verify_across_sections deal with it once every section ran, as on a single section.
	outcome: a dict that receives, for _restore_across_sections and _verify_across_sections: 'removed' (True when a
	removal took anything away), 'restored' (the rows the repair step wrote again), 'verified' (the rows verified),
	'failures' (the A / M rows that failed the verify), 'deletes' (the D rows that passed) and 'identities' (each A / M
	row that passed: its entry's _entry_identity right after the verify; each skipped row not verified: planning's).
	"""
	conflicts = _section_conflicts(plan)
	todo = _section_todo(plan)
	skipped = [check.row for check in plan.checks if check.action == 'skip' and check.row.op != 'D']
	# Taken right before the writes: a section's verify sees only what its own writes did.
	before = _entry_snapshots(plan.target_root, skipped, plan.metadata, max_workers) if todo else {}
	restored, removed = _apply_rows(todo, plan.volume_roots, plan.target_root, max_workers, verbose, full_hash,
		forced_rows=[check.row for check in conflicts], metadata=plan.metadata, skipped=skipped)
	restored_rows = set(restored)
	changed = []
	if todo:
		unrestored = [row for row in skipped if row not in restored_rows]
		after = _entry_snapshots(plan.target_root, unrestored, plan.metadata, max_workers)
		changed = [row for row in unrestored if after[row] != before[row]]
	verified, passed = todo + restored + changed, []
	failed = _verify_rows(verified, plan.target_root, compare_hash, full_hash, max_workers, plan.metadata, passed=passed,
		tz_tolerant=plan.tz_tolerant)
	if outcome is not None:
		# Skipped rows not verified here keep planning's entry, so the final pass across sections sees an earlier
		# section's change as well as a later one's.
		verified_rows, passed_rows = set(verified), set(passed)
		identities = {row: plan.skipped_identities.get(row) for row in skipped if row not in verified_rows}
		identities.update(_identities(plan.target_root, passed))
		outcome.update(removed=bool(removed), restored=restored, verified=verified, deletes=[row for row in passed if row.op == 'D'],
			identities=identities, failures={row for row in verified if row.op != 'D' and row not in passed_rows})
	return {
		'deleted': sum(1 for row in todo if row.op == 'D'),
		'added': sum(1 for row in todo if row.op == 'A'),
		'modified': sum(1 for row in todo if row.op == 'M'),
		'skipped': len(plan.checks) - len(todo) - len(restored),
		'restored': len(restored),
		'forced': len(conflicts),
		'failed': failed,
	}

def _restore_across_sections(ran, max_workers, verbose, full_hash, compare_hash):
	"""The repair step across sections, once every section ran (or the loop stopped after a failed one).

	A section's own repair step (_apply_rows) sees only its own removals, but a delete in one section can reach,
	through a symlinked directory, an entry another section skipped as already done (a mount below the target, a
	partition shown inside another). ran: [(plan, summary, outcome)] for the sections applied, outcome as
	_apply_section fills it. When any of them removed anything, every one's skipped A / M rows are lstat'ed again; a
	missing one is written again with its own section's root, payload and metadata setting, through the guarded
	writes _apply_rows uses (the directories of every section first), and verified. Nothing is removed: an entry of
	another type in a skipped row's place was put there by another row, so it is left and fails that row's verify. A
	row that failed its section's verify (outcome 'failures': already counted, a restore of its own among them) is not
	tried again. The summaries are updated ('restored', 'skipped', 'failed'), and the outcomes ('verified',
	'identities') for _verify_across_sections.
	"""
	if not any(outcome.get('removed') for _, _, outcome in ran):
		return
	lost = []
	for plan, summary, outcome in ran:
		tried = outcome.get('failures', set())
		rows = [check.row for check in plan.checks if check.action == 'skip' and check.row.op != 'D' and check.row.path != './'
			and check.row not in tried and not _holds_type(_key_path(plan.target_root, check.row.path), check.row.new)]
		if rows:
			lost.append((plan, summary, outcome, rows, []))
	missing = [(plan, row) for plan, _, _, rows, _ in lost for row in rows if not os.path.lexists(_key_path(plan.target_root, row.path))]
	if missing:
		plan, row = missing[0]
		example = row.path if plan.name == 'root' else f'[{plan.name}] {row.path}'
		print(f"Restoring {len(missing)} entr{'y' if len(missing) == 1 else 'ies'} skipped as already done that a removal "
			f"elsewhere in the patch took away, e.g. {_printable_path(example)}")
	for directories in (True, False):
		for plan, _, _, rows, written in lost:
			# Still missing: a restore of another section's row may have just written the same entry.
			batch = [row for row in rows if row.new.startswith('d:') == directories
				and not os.path.lexists(_key_path(plan.target_root, row.path))]
			if batch:
				_apply_rows(batch, plan.volume_roots, plan.target_root, max_workers, verbose, full_hash, metadata=plan.metadata)
				written.extend(batch)
	for plan, summary, outcome, rows, written in lost:
		summary['restored'] = summary.get('restored', 0) + len(written)
		summary['skipped'] -= len(written)
		passed = []
		summary['failed'] += _verify_rows(rows, plan.target_root, compare_hash, full_hash, max_workers, plan.metadata, passed=passed,
		tz_tolerant=plan.tz_tolerant)
		outcome['verified'] = list(outcome.get('verified', ())) + rows
		# A row that passed its section's verify and fails here must not be checked (and counted) again at the end.
		identities = outcome.setdefault('identities', {})
		for row in rows:
			identities.pop(row, None)
		identities.update(_identities(plan.target_root, passed))

def _verify_across_sections(ran, max_workers, full_hash, compare_hash):
	"""The final verify once more than one section ran, after _restore_across_sections.

	A section is verified before the next one runs, so a later section (or a restore) that reaches one of its
	entries through a symlinked directory would go unseen; nor does a section's verify cover what an earlier section
	did to a row it skipped (see _apply_section). On a single section the same contradictory patch fails at verify.
	ran as for _restore_across_sections. Every D row that passed its verify is verified again (an lstat; the
	case-only rename exception of _verify_rows still applies, with the section's verified A / M rows). Every
	directory row that passed, or that its section skipped without verifying, is verified again (no hashing): a
	directory is written in place, keeping its inode. Every other A / M row that passed, or that its section skipped
	without verifying, is lstat'ed and verified again only when its entry (_entry_identity, recorded right after its
	verify, or while planning) changed or is gone. A row that failed its section's verify is not verified again.
	Failures are reported as verify errors and added to the section's summary.
	"""
	if len(ran) < 2:
		return
	for plan, summary, outcome in ran:
		rows = list(outcome.get('deletes', ()))
		rows += [row for row, identity in outcome.get('identities', {}).items()
			if row.new.startswith('d:') or _entry_identity(_key_path(plan.target_root, row.path)) != identity]
		if rows:
			summary['failed'] += _verify_rows(rows, plan.target_root, compare_hash, full_hash, max_workers, plan.metadata,
				written_rows=outcome.get('verified', ()), tz_tolerant=plan.tz_tolerant)

def _trigger_automount(mount_point):
	"""Enter mount_point so that its automount (autofs) mounts what it stands for: a lookup through it (mount_point/.),
	since a plain stat of the mount point itself does not trigger one. A failure is left to the caller's new look at
	mountinfo."""
	try:
		os.stat(os.path.join(mount_point, '.'))
	except OSError:
		pass

def _autofs_is_direct(entries, real, prefix):
	"""True when the autofs mount standing at real/prefix (the target's own, the deepest one holding real, when prefix is
	'') is a direct map: mountinfo's super options carry 'direct'. An indirect map ('indirect') or an offset ('offset') is
	mounted only through its keys, never by a lookup of the mount point."""
	point = os.path.join(real, prefix) if prefix else real
	found = None
	for entry in entries:
		inside = entry['mount_point'].rstrip(os.sep) + os.sep
		if entry['fstype'] == 'autofs' and (entry['mount_point'] == point if prefix else (point.rstrip(os.sep) + os.sep).startswith(inside)):
			if found is None or len(entry['mount_point']) >= len(found['mount_point']):
				found = entry
	return found is not None and 'direct' in found.get('super_options', ())

def _trigger_automounts(target_root, rows, entries):
	"""mountinfo entries after triggering each visible direct automount (autofs, super option 'direct') at or below
	target_root that rows write into (rows _rows_by_scope groups under it, the target's own scope included); entries as
	given when there is none. Other automounts (/net, NFS home directories) are left alone, and so are indirect maps
	(a lookup of their mount point mounts nothing; apply_patch_tree refuses a patch writing into one)."""
	scopes = _mount_scopes(target_root, entries)
	grouped = _rows_by_scope(rows, scopes)
	real = os.path.realpath(target_root)
	points = [os.path.join(real, prefix) if prefix else real
		for prefix, fs_type, _ in scopes if fs_type == 'autofs' and prefix in grouped and _autofs_is_direct(entries, real, prefix)]
	for point in points:
		_trigger_automount(point)
	return _mountinfo_entries() if points else entries

def apply_patch_tree(volume_roots, target_root, force=False, max_workers=1, verbose=False, volume_names=None, store_note=False):
	"""Apply a patch whose volumes are mounted (or unpacked) at volume_roots onto directory target_root.

	Returns {'deleted', 'added', 'modified', 'skipped', 'restored', 'forced', 'failed'}. Raises RuntimeError
	for a malformed or incomplete patch, or when conflicts are not overridden.
	Another process modifying the target concurrently during an apply is out of scope
	(residual race between the containment checks and the writes).
	Files and symlinks are replaced atomically (a temporary sibling renamed over the target),
	so running processes keep the old file and every target ends either old or new.
	Paths are followed through symlinked directories that resolve inside target_root, for
	deletions and writes alike; a patch that would delete or write through a symlink leading
	outside it is refused before anything changes, even when forced (and before any conflict prompt).
	Only conflicts the user forced may have a whole directory tree removed.
	An interrupted apply leaves new directories 0700 and root-owned.
	A hard kill mid-apply can leave new directories with default metadata (it is applied
	only after every write); the re-run then reports those A rows as conflicts and needs -fa.
	Rows are planned per mount (the target's own, and each filesystem mounted below it, from
	/proc/self/mountinfo): on FAT, exFAT or NTFS by content only (on FAT with the timezone tolerance, see states_equal), on FAT, exFAT or HFS+ (not HFSX) with
	names matched case-insensitively (see check_patch_target). A write skipped as already done that a
	delete then takes away (a case-insensitive filesystem hpcp does not recognise, a symlinked directory
	alias, also from one mount into another) is written again and counted as restored (see _apply_rows
	and _restore_across_sections). With more than one mount patched, what one mount's rows or a
	restore changed in another is verified again at the end (see _verify_across_sections), so a
	contradictory patch fails as it would on a single filesystem.
	A direct automount (autofs) the patch writes into is triggered before the scopes are planned (see _trigger_automounts); one that cannot be mounted, and an indirect map, are refused before anything changes.
	"""
	meta, rows, volume_roots = load_patch_volumes(volume_roots, volume_names)
	target_root = os.path.realpath(target_root)  # once: what every look and every write below is about (_inside_root)
	if store_note and meta.get('layout') == 'store':
		example = rows[0].path if rows else ''
		print(f"Note: this patch uses image-store layout; paths such as {example!r} are resolved under {target_root}")
	# An automounted filesystem the patch writes into (an ESP systemd mounts on demand) is mounted first, so it is
	# planned as what it holds; one that stays an automount is refused before anything changes.
	entries = _trigger_automounts(target_root, rows, _mountinfo_entries())
	scopes = _mount_scopes(target_root, entries)
	grouped = _rows_by_scope(rows, scopes)
	real = os.path.realpath(target_root)
	for prefix, fs_type, _ in scopes:
		if fs_type == 'autofs' and prefix in grouped:
			point = os.path.join(real, prefix) if prefix else real
			if _autofs_is_direct(entries, real, prefix):
				raise RuntimeError(f'Patch error: {point} is an automount (autofs) that could not be mounted; mount it and re-run')
			raise RuntimeError(f"Patch error: {point} is an indirect automount map (autofs); hpcp does not write into one: leave it out of the patch "
				f"(-e '{'/' + prefix if prefix else ''}/*' when generating) or mount what it needs and re-run")
	with _patch_hash_settings(meta) as (compare_hash, full_hash):
		plans = []
		for prefix, fs_type, source in scopes:
			if prefix and prefix not in grouped:
				continue
			fs_type = _scope_fs_type(fs_type, source)
			plans.append(_plan_section(prefix + '/' if prefix else 'root', grouped.get(prefix, []), volume_roots, target_root,
				compare_hash, full_hash, max_workers, _has_posix_metadata(fs_type), _has_case_insensitive_names(fs_type, source),
				tz_tolerant=_is_fat(fs_type)))
		for plan in plans:
			_preflight_section(plan)
		_resolve_section_conflicts(plans, force)
		ran, stopped = [], None
		for plan in plans:
			outcome = {}
			ran.append((plan, _apply_section(plan, max_workers, verbose, full_hash, compare_hash, outcome), outcome))
			if ran[-1][1]['failed']:
				stopped = plan.name
				break
		_restore_across_sections(ran, max_workers, verbose, full_hash, compare_hash)
		_verify_across_sections(ran, max_workers, full_hash, compare_hash)
	summaries = [summary for _, summary, _ in ran]
	summary = {key: sum(part[key] for part in summaries) for key in summaries[0]}
	print('Patch summary: ' + ', '.join(f'{key} {value}' for key, value in summary.items()))
	if stopped is not None and len(summaries) < len(plans):
		eprint(f'Patch verify error: stopping: scope {stopped} failed; the filesystems mounted below were not patched; '
			'fix the cause and re-run')
	return summary

def _probe_fs_type(device, *limits):
	"""Filesystem type of device from `blkid -p` ('' when unknown). A failed probe leaves nothing in ERRORS. limits: options of
	blkid's ('-u', 'filesystem': only what holds files, not swap, LVM, RAID or LUKS)."""
	error_count = len(ERRORS)
	try:
		output = run_command_in_multicmd_with_path_check(['blkid', '-p', *limits, '-s', 'TYPE', '-o', 'value', device], quiet=True, extra_env=_C_LOCALE)
	except Exception:
		output = []
	finally:
		del ERRORS[error_count:]
	return next((line.strip() for line in output if line.strip()), '')

def _ro_mount_options(device):
	"""Read-only mount options that also work for cloned (duplicate-UUID) xfs and dirty ext3/4 journals."""
	return {'xfs': _XFS_RO_MOUNT_OPTIONS, 'ext3': 'ro,noload', 'ext4': 'ro,noload'}.get(_probe_fs_type(device), 'ro')

def _rw_mount_command(device, mount_point):
	"""The read-write mount command for device: a clone of a mounted xfs (a golden image, an image of a live node's
	disk) carries the same UUID, which xfs refuses to mount twice without nouuid."""
	if _probe_fs_type(device) == 'xfs':
		return ['mount', '-o', 'nouuid', device, mount_point]
	return ['mount', device, mount_point]

def _dd_source_mount_command(device, mount_point, entries=None):
	"""The mount command for a -dd source partition, which is only read. One not mounted yet is mounted read-only, with
	nouuid for a cloned xfs; unlike _ro_mount_options this keeps log / journal recovery, so a dirty source is copied in
	its recovered state. One already mounted (a live system disk) shares its live filesystem, and the kernel refuses a
	mount that would change that filesystem's read-only state: it is mounted plainly when read-write (as before 9.73)."""
	entries = _mountinfo_entries() if entries is None else entries
	try:
		devnum = _device_number(device)
	except OSError:
		devnum = None
	live = [entry for entry in entries if _entry_matches(entry, devnum, device)]
	if live and not any('ro' in entry['super_options'] for entry in live):
		return ['mount', device, mount_point]
	if _probe_fs_type(device) == 'xfs':
		return ['mount', '-o', 'ro,nouuid', device, mount_point]
	return ['mount', '-o', 'ro', device, mount_point]

def _mount_single_fs_image(image, read_only, mount_points, loop_devices):
	"""Attach image, mount its largest partition (or the whole partitionless image), return the mount point + os.sep."""
	if not os.path.exists(image):
		raise RuntimeError(f'Diff image error: image {os.path.abspath(image)} does not exist{_expand_hint(image)}')
	image = os.path.abspath(image)
	if os.geteuid() != 0:
		print(f"Warning: mounting {image} usually needs root privileges", file=sys.stderr)
	loop_device = _attach_disk(image, read_only, loop_devices)
	partitions = get_partitions(loop_device)
	if len(partitions) > 1:
		print(f"Warning: {image} has {len(partitions)} partitions; using the largest one. Use -dd for whole-disk images.", file=sys.stderr)
	target = get_largest_partition(loop_device) if partitions else loop_device
	mount_point = _mount_directory(mount_points)
	if read_only:
		# lsblk reads udev's cache, which a fresh loop device may not have yet; blkid -p reads the device.
		options = _ro_mount_options(target)
		command = ['mount', '-o', options, target, mount_point]
	else:
		command = _rw_mount_command(target, mount_point)
	run_command_in_multicmd_with_path_check(command, strict=False)
	if not _is_mount_point(mount_point):
		raise RuntimeError(f'Diff image error: cannot mount {target} from {image}')
	return mount_point + os.sep

def _drop_lost_found(entry_map):
	"""entry_map without lost+found/ and everything under it (mkfs.ext4 puts one on every image root)."""
	return {key: path for key, path in entry_map.items() if not key.startswith('lost+found/')}

def _inside_excludes(paths, roots):
	"""Rooted exclude patterns (matched against '/' + a path inside a listed tree; see _rooted_excludes), one for each
	of paths that lies strictly inside one of roots: its path relative to that root, compared by real path. Used for
	this run's mount points and inputs, so both listings leave them out. A root itself is never excluded."""
	patterns = set()
	for path in paths:
		path_real = os.path.realpath(path)
		for root in roots:
			root_real = os.path.realpath(root)
			if path_real.startswith(root_real.rstrip(os.sep) + os.sep):
				patterns.add(glob.escape(os.sep + os.path.relpath(path_real, root_real)))
	return patterns

def _rooted_excludes(patterns, root):
	"""patterns written for '/' + a path inside the tree at root, as patterns for the real paths under root.

	root's own path, glob-escaped, goes in front of each, so a real path matches exactly when its '/'-rooted path does:
	'/var/log/*' under /tmp/tmpab12 becomes '/tmp/tmpab12/var/log/*', and '*/tmp/*' matches a tmp/ inside the tree,
	never the tree's own (temporary) mount path. Nothing changes for root '/'."""
	prefix = glob.escape(os.path.abspath(root).rstrip(os.sep))
	return frozenset(prefix + pattern for pattern in patterns)

def _refuse_root_exclude(exclude, root=None):
	"""Refuse a user exclude pattern that leaves the compared tree's root out: the whole tree would drop out of one
	listing (a directory source's walker tests its root) and not the other, so the patch could delete everything.

	root None: a mounted filesystem (-si image, -dd -diff section), whose patterns are matched against '/' + the path
	inside it; else a directory source, whose patterns are matched against its real paths."""
	for pattern in sorted(exclude or ()):
		if root is None:
			hit, what = fnmatch.fnmatch(os.sep, pattern), 'the filesystem'
		else:
			hit, what = is_excluded(os.path.abspath(root), [pattern]), os.path.abspath(root)
		if hit:
			raise RuntimeError(f"Invalid arguments: exclude pattern {pattern!r} matches the root of {what}: it would leave the whole tree out of the comparison; remove it")

def process_get_diff_image(src_paths, src_image, dest_paths, dest_image, output, mount_points, loop_devices,
		exclude=None, full_hash=False, dest_image_size=0, max_workers=multiprocessing.cpu_count(),
		parallel_file_listing=False, verbose=False):
	"""Write a patch image that turns the base (-d DIR / -di IMG) into the new tree (src_path DIR / -si IMG).

	This run's own mount points are left out of both listings. When an image is compared root
	to root, lost+found/ at the root (and everything under it) is left out of both listings.
	Returns the patch path, or None when the trees do not differ (no image is created).
	"""
	if src_image:
		images = _path_words(src_image)
		if len(images) != 1:
			raise RuntimeError(f'Invalid arguments: -diff needs exactly one -si image, got {images}')
		_refuse_root_exclude(exclude)
		new_root = _mount_single_fs_image(images[0], True, mount_points, loop_devices)
		new_name, new_is_dir = os.path.basename(images[0]), False
	else:
		paths = _path_words(src_paths)
		if len(paths) != 1 or not os.path.isdir(paths[0]):
			raise RuntimeError(f'Invalid arguments: -diff needs exactly one existing source directory, got {src_paths}')
		new_root = os.path.abspath(paths[0])
		exclude = _by_every_name(exclude, [new_root])
		_refuse_root_exclude(exclude, new_root)
		new_name, new_is_dir = os.path.basename(os.path.normpath(new_root)) or 'root', True
	if dest_image:
		base_root = _mount_single_fs_image(dest_image, True, mount_points, loop_devices)
		base_name, base_is_image = os.path.basename(dest_image), True
	else:
		bases = _path_words(dest_paths)
		if len(bases) != 1 or not os.path.isdir(bases[0]):
			raise RuntimeError(f'Invalid arguments: -diff needs exactly one existing base directory (-d), got {dest_paths}')
		base_root = os.path.abspath(bases[0])
		base_name, base_is_image = os.path.basename(os.path.normpath(base_root)) or 'root', False
	layout = 'store' if new_is_dir and base_is_image else 'root'
	# Store layout lists only the new tree's own subtree inside the store (see build_store_maps).
	base_listed = os.path.join(base_root, os.path.relpath(os.path.abspath(new_root), os.sep)) if layout == 'store' else base_root
	# This run's mount points, and its inputs inside a directory being compared (the -si / -di image files, the base
	# and new directories), stay out of both listings: `-diff / -di /root/golden-v1.img` must not ship the image.
	internal = _inside_excludes(_mount_directories(mount_points), (new_root, base_listed))
	directories = [root for root, is_dir in ((new_root, new_is_dir), (base_root, not base_is_image)) if is_dir]
	images_in = [path for path in (images[0] if src_image else None, dest_image) if path]
	internal |= _inside_excludes(images_in + directories, directories)
	if src_image:
		# A mounted source: patterns are matched against '/' + the path inside each filesystem.
		new_map, base_map = build_rooted_maps(new_root, base_root, frozenset(exclude or ()) | internal, max_workers, parallel_file_listing)
	else:
		# A directory source: patterns are matched against its real paths, as in copy mode.
		exclude = frozenset(exclude or ()) | _rooted_excludes(internal, new_root)
		if layout == 'store':
			new_map, base_map = build_store_maps(new_root, base_root, exclude, max_workers, parallel_file_listing)
		else:
			new_map, base_map = build_root_maps(new_root, base_root, exclude, max_workers, parallel_file_listing)
	new_base = os.sep if layout == 'store' else new_root
	if layout == 'root' and (src_image or dest_image):
		# On both sides: `-si golden.img -d /` must not delete or replace the live root's own lost+found/.
		new_map = _drop_lost_found(new_map)
		base_map = _drop_lost_found(base_map)
	if any(_is_reserved_key(key) for key in new_map):
		raise RuntimeError(f'Diff image error: {new_root} contains {DIFF_DIR_NAME}, which hpcp reserves for patch metadata')
	if not output or output == 'auto':
		output = f'DIFF_{new_name}_TO_{base_name}_{int(time.time())}.img'
	output = os.path.abspath(output)
	if os.path.lexists(output):
		raise RuntimeError(f'Diff image error: output {output} already exists')
	# Modes and owners on FAT, exFAT and NTFS come from mount options: compare content only when either side is one.
	entries = _mountinfo_entries()
	metadata = _compare_metadata((new_root, base_root), entries)
	# Files on FAT on either side (the root itself, or a mount below it such as /boot/efi) are hashed in full.
	fat_paths = _paths_on_fat(new_map.values(), new_root, entries) | _paths_on_fat(base_map.values(), base_root, entries)
	scan = {}
	rows = compute_changes(new_map, base_map, full_hash=full_hash, max_workers=max_workers, metadata=metadata, fat_paths=fat_paths, scan=scan)
	# Fail here, before any image exists, on rows every apply would reject.
	_validate_patch_rows(rows)
	meta = make_patch_meta(rows, new_name, base_name, layout, full_hash)
	print(f"Changes: {meta['added']} added, {meta['modified']} modified, {meta['deleted']} deleted; payload {format_bytes(meta['payload_bytes'])}B")
	if not rows:
		print(f"No differences between {new_root} and {base_root}; no patch image created.")
		return None
	init_size = _payload_allocation(rows)
	if os.geteuid() != 0:
		print("Warning: creating a patch image usually needs root privileges (loop devices, mkfs, mount)", file=sys.stderr)
	target_mount_point = _mount_directory(mount_points)
	count, _ = _plan_dest_images(init_size, dest_image_size)
	_claim_volume_names(output, count)
	volume_roots = create_image(output, target_mount_point, loop_devices, [], mount_points, max_workers=max_workers,
		dest_image_size=dest_image_size, init_size=init_size)
	build_patch_tree(rows, new_base, volume_roots, meta, max_workers=max_workers, verbose=verbose, scan=scan)
	extra = f" (+{len(volume_roots) - 1} more volume(s))" if len(volume_roots) > 1 else ''
	print(f"Patch image written to {output}{extra}")
	return output

def _patch_layout(volume_roots):
	"""layout of the first readable manifest among the volumes ('root' when none can be read)."""
	for volume_root in volume_roots:
		try:
			return read_manifest(_patch_file(volume_root, 'manifest')).get('layout', 'root')
		except (OSError, RuntimeError):
			continue
	return 'root'

def process_load_diff_image(load_diff_image, src_paths, dest_paths, dest_image, mount_points, loop_devices,
		force=False, max_workers=multiprocessing.cpu_count(), verbose=False, dd=False):
	"""Mount every -siff volume and apply the patch: a disk patch to -d DISK (or one path), a
	single-filesystem patch to -di IMG, -d DIR, or a single positional path."""
	images = _path_words(load_diff_image)
	if not images:
		raise RuntimeError(f'Incomplete patch: no patch image found for {load_diff_image}')
	volume_roots = [_mount_single_fs_image(image, True, mount_points, loop_devices) for image in images]
	volume_names = [os.path.abspath(image) for image in images]
	if _patch_layout(volume_roots) == 'disk':
		if dest_image:
			raise RuntimeError('Invalid arguments: disk patches take the target disk with -d (or a single path), not -di')
		targets = _path_words(dest_paths or src_paths)
		if len(targets) != 1 or os.path.isdir(targets[0]):
			raise RuntimeError(f'Invalid arguments: a disk patch needs exactly one target disk (block device or disk image file), got {dest_paths or src_paths}')
		return apply_disk_patch(volume_roots, targets[0], mount_points, loop_devices, force=force, max_workers=max_workers,
			verbose=verbose, volume_names=volume_names)
	if dd:
		raise RuntimeError('Invalid arguments: -dd with -siff needs a disk patch; this is a single-filesystem patch')
	if dest_image:
		target_root = _mount_single_fs_image(dest_image, False, mount_points, loop_devices)
		store_note = False
	else:
		targets = _path_words(dest_paths or src_paths)
		if len(targets) != 1 or not os.path.isdir(targets[0]):
			raise RuntimeError(f'Invalid arguments: -siff needs exactly one existing target directory, got {dest_paths or src_paths}')
		target_root = os.path.abspath(targets[0])
		store_note = target_root != os.path.abspath(os.sep)
	try:
		return apply_patch_tree(volume_roots, target_root, force=force, max_workers=max_workers, verbose=verbose,
			volume_names=volume_names, store_note=store_note)
	finally:
		# A directory on a filesystem someone else mounted is written to the page cache only (see apply_disk_patch).
		_syncfs(target_root)

def _validate_diff_args(get_diff_image, load_diff_image, force_apply, src_path, src_image, dest_paths, dest_image,
		dd=False, remove=False, remove_extra=False, target_file_list=None, compare_file_list=False,
		diff_file_list=None, tar_diff_file_list=False, content_only=False):
	"""Check -diff / -siff / -fa combinations before anything is mounted.

	Returns (get_diff_image, src_path). A -diff value that is an existing directory is the
	source path that argparse swallowed (`hpcp -diff /new -d /base`); it is moved back.
	"""
	src_path = list(src_path or [])
	dest_paths = list(dest_paths or [])
	if force_apply and not load_diff_image:
		raise RuntimeError('Invalid arguments: -fa / --force_apply only applies together with -siff')
	if get_diff_image and load_diff_image:
		raise RuntimeError('Invalid arguments: -diff and -siff cannot be used together')
	mode = '-siff' if load_diff_image else '-diff'
	clashes = [flag for flag, enabled in (('-rm/-rf', remove), ('-rme', remove_extra), ('-fl', target_file_list),
		('-cfl', compare_file_list), ('-dfl', diff_file_list), ('-tdfl', tar_diff_file_list), ('-co', content_only)) if enabled]
	if clashes:
		raise RuntimeError(f'Invalid arguments: {mode} cannot be combined with {", ".join(clashes)}')
	if load_diff_image:
		if src_image:
			raise RuntimeError('Invalid arguments: -siff takes no -si image; give the patch volumes with -siff')
		targets = (1 if dest_image else 0) + len(dest_paths)
		if targets and src_path:
			raise RuntimeError(f'Invalid arguments: -siff takes no source paths when -d / -di is given, got {src_path}')
		if not targets:
			targets = len(src_path)
		if targets != 1:
			raise RuntimeError(f'Invalid arguments: -siff needs exactly one target (-d DIR, -di IMG or one path), got {targets}')
		return get_diff_image, src_path
	if dd:
		if src_image or dest_image:
			raise RuntimeError('Invalid arguments: -dd -diff takes the new disk as a path and the old disk with -d (no -si / -di)')
		if get_diff_image not in (None, 'auto') and os.path.lexists(get_diff_image):
			# The output must not exist, so an existing path is the new disk argparse took as the patch name.
			print(f"Note: -diff value {get_diff_image} exists; using it as the new disk and generating the patch name")
			src_path = [get_diff_image] + src_path
			get_diff_image = 'auto'
		if len(src_path) != 1:
			raise RuntimeError(f'Invalid arguments: -dd -diff needs exactly one new disk (a path), got {len(src_path)}')
		if len(dest_paths) != 1:
			raise RuntimeError(f'Invalid arguments: -dd -diff needs exactly one old disk (-d), got {len(dest_paths)}')
		return get_diff_image, src_path
	if get_diff_image not in (None, 'auto') and os.path.isdir(get_diff_image):
		print(f"Note: -diff value {get_diff_image} is an existing directory; using it as the source and generating the patch name")
		src_path = [get_diff_image] + src_path
		get_diff_image = 'auto'
	sources = len(src_path) + len(src_image or [])
	if sources != 1:
		raise RuntimeError(f'Invalid arguments: -diff needs exactly one source (a directory or one -si image), got {sources}')
	bases = (1 if dest_image else 0) + len(dest_paths)
	if bases != 1:
		raise RuntimeError(f'Invalid arguments: -diff needs exactly one base (-d DIR or -di IMG), got {bases}')
	return get_diff_image, src_path

#%% ---- Disk Patch ----
_ESP_TYPE_GUID = 'C12A7328-F81F-11D2-BA4B-00A0C93EC93B'

def _sysfs_block_name(device):
	"""device's name in /sys/class/block: its real path below /dev with each '/' spelled '!', as the
	kernel does (/dev/cciss/c0d0 is cciss!c0d0); the base name of a node outside /dev."""
	real = os.path.realpath(device)
	if real.startswith('/dev/'):
		return real[len('/dev/'):].replace('/', '!')
	return os.path.basename(real)

def _is_kernel_partition(device, sys_block_path='/sys/class/block'):
	"""True when the kernel keeps device as a partition: its sysfs directory holds a 'partition' file."""
	return os.path.exists(os.path.join(sys_block_path, _sysfs_block_name(device), 'partition'))

def _partition_devices(disk, sys_block_path='/sys/class/block'):
	"""{partition number: device path} for disk, using the kernel's partition number, not the name suffix.

	Only the disk's own partitions count: the real child directories of its sysfs node that hold
	a 'partition' file. Other descendants (a partitioned md array built on its partitions) do not.
	A '!' in a sysfs name is a '/' in /dev (cciss!c0d0p1 is /dev/cciss/c0d0p1).
	"""
	result = {}
	disk_dir = os.path.join(sys_block_path, _sysfs_block_name(disk))
	try:
		children = os.listdir(disk_dir)
	except OSError:
		return result
	for child in children:
		child_dir = os.path.join(disk_dir, child)
		if os.path.islink(child_dir):
			continue
		try:
			with open(os.path.join(child_dir, 'partition')) as f:
				result[int(f.read().strip())] = _dev_path(child)
		except (OSError, ValueError):
			continue
	return result

def _udev_settle():
	"""Wait until udev has handled its queued events, up to 10 s (quietly; nothing when udevadm is missing).
	A partition re-read settles in milliseconds; the cap keeps one stuck udev event ( a hung multipath path ) from
	holding every partition listing for udevadm's default 120 s."""
	if check_path('udevadm'):
		error_count = len(ERRORS)
		try:
			run_command_in_multicmd_with_path_check(['udevadm', 'settle', '--timeout=10'], quiet=True)
		finally:
			del ERRORS[error_count:]

def _settle_partitions(disk, numbers, timeout=10):
	"""{number: device} once udev is idle and every partition in numbers has its device node.

	udev re-reads a whole disk's partition table after the disk is closed from writing (a new
	loop device, an MBR or GPT write, an sgdisk read), removing and re-adding the partition nodes meanwhile.
	Raises RuntimeError('Disk layout mismatch: ...') when a node is still missing after timeout seconds.
	"""
	_udev_settle()
	deadline = time.time() + timeout
	while True:
		devices = _partition_devices(disk)
		missing = [number for number in numbers if number not in devices or not os.path.exists(devices[number])]
		if not missing:
			return devices
		if time.time() >= deadline:
			raise RuntimeError(f'Disk layout mismatch: the kernel shows no device for partition(s) {missing} of {disk}; re-read its partition table (partprobe) first')
		time.sleep(0.1)

def _stable_fs_params(value, key=''):
	"""value without what differs between two copies of one filesystem: device paths (xfs_info's
	meta-data=/dev/...) and ext runtime-state features (needs_recovery, orphan_present, ...)."""
	if isinstance(value, dict):
		return {name: _stable_fs_params(item, name) for name, item in value.items()
			if not (isinstance(item, str) and item.startswith('/dev/'))}
	if key == 'features' and isinstance(value, list):
		return [feature for feature in value if feature not in _EXT_RUNTIME_FEATURES]
	return value

def _fs_params_text(params):
	"""Stable text form of probe_fs_params() output for disk.tsv (see _stable_fs_params)."""
	params = _stable_fs_params(params or {})
	return ';'.join(f'{key}={params[key]}' for key in sorted(params))

_UDEV_HEX_ESCAPE_RE = re.compile(rb'\\x([0-9a-fA-F]{2})')
# multiCMD's backslashreplace escape of an output byte that is not UTF-8: always 0x80 or above, in lowercase. Only
# these \x80-\xff escapes are decoded on a raw `-o value` line: a label's own literal '\x41' text stays.
_BACKSLASHREPLACE_RE = re.compile(rb'\\x([89a-f][0-9a-f])')
# blkid -o udev keeps an *_ENC value in a 265-byte buffer: a longer one comes out cut, at times mid-escape (a\x2).
# Counted in UTF-8 bytes, as the buffer is: blkid keeps UTF-8 as it is, so a multibyte label is cut in fewer characters.
_UDEV_ENC_CUT_BYTES = 261
_UDEV_PARTIAL_ESCAPE_RE = re.compile(r'\\(x[0-9a-fA-F]?)?$')
# The filesystems whose label can pass 127 bytes and whose own tool reads it (see _probe_identity).
_LABEL_READERS = {'btrfs': ['btrfs', 'filesystem', 'label'], 'ntfs': ['ntfslabel']}

def _udev_decode(value):
	"""A blkid `-o udev` *_ENC value as text, with the original bytes: blkid writes unsafe bytes (a space, a
	backslash, bytes that are not UTF-8) as \\xNN and the rest as UTF-8, and multiCMD decodes undecodable output
	bytes to the same escape. Bytes that are not UTF-8 are kept with surrogateescape."""
	data = value.encode('utf-8', 'surrogateescape')
	data = _UDEV_HEX_ESCAPE_RE.sub(lambda match: bytes([int(match.group(1), 16)]), data)
	return data.decode('utf-8', 'surrogateescape')

def _probe_identity(device):
	"""(fs_type, fs_uuid, fs_label) of device from a low-level `blkid -p -o udev` probe, read exactly ('' when
	nothing is found).

	-o udev gives encoded forms (ID_FS_UUID_ENC, ID_FS_LABEL_ENC; see _udev_decode). -o export prints bytes above
	127 in M- notation in every locale, so a label such as 'röot' would read back mangled. No blkid cache, so a
	label or UUID this run just changed reads back as it is on disk; exact keys, so UUID_SUB (btrfs) and
	LABEL_FATBOOT (FAT) never stand in for UUID and LABEL.
	An ID_FS_LABEL_ENC value of 261 bytes or more, or one ending in a partial escape, may have been cut (blkid keeps
	it in a 265-byte buffer; a long btrfs, NTFS, f2fs or udf label full of spaces needs more): the label is then
	read raw (_probe_raw_label).
	A btrfs or NTFS label comes from that filesystem's own tool (_LABEL_READERS): blkid 2.23.2 (EL7) cuts every label
	at 127 bytes and trims what is left, so no length shows the cut.
	"""
	error_count = len(ERRORS)
	try:
		output = run_command_in_multicmd_with_path_check(['blkid', '-p', '-o', 'udev', device], quiet=True, extra_env=_C_LOCALE)
	finally:
		# blkid exits 2 when it finds nothing (BIOS boot and other raw partitions).
		del ERRORS[error_count:]
	values = {}
	for line in output:
		key, sep, value = line.rstrip('\r\n').partition('=')
		if sep:
			values[key] = value
	uuid = values.get('ID_FS_UUID_ENC', values.get('ID_FS_UUID', ''))
	label = values.get('ID_FS_LABEL_ENC', '')
	fs_type = values.get('ID_FS_TYPE', '')
	exact_label = _probe_tool_label(fs_type, device) if label else None
	if not exact_label and (len(label.encode('utf-8', 'surrogateescape')) >= _UDEV_ENC_CUT_BYTES or _UDEV_PARTIAL_ESCAPE_RE.search(label)):
		exact_label = _probe_raw_label(device)
	return fs_type, _udev_decode(uuid), exact_label if exact_label else _udev_decode(label)

def _label_printed_raw(command):
	"""The label command prints raw on its first line (None when it prints nothing; a failure leaves nothing in ERRORS).

	multiCMD writes each output byte that is not UTF-8 as \\xNN (0x80 and above); those become the bytes again, kept
	with surrogateescape. A backslash in the label itself is printed as it is and stays: _udev_decode would read a
	label's own '\\x41' as 'A'.
	"""
	error_count = len(ERRORS)
	try:
		output = run_command_in_multicmd_with_path_check(command, quiet=True, extra_env=_C_LOCALE)
	finally:
		del ERRORS[error_count:]
	if not output:
		return None
	data = output[0].rstrip('\r\n').encode('utf-8', 'surrogateescape')
	data = _BACKSLASHREPLACE_RE.sub(lambda match: bytes([int(match.group(1), 16)]), data)
	return data.decode('utf-8', 'surrogateescape')

def _probe_raw_label(device):
	"""device's label from `blkid -p -o value -s LABEL` (see _label_printed_raw)."""
	return _label_printed_raw(['blkid', '-p', '-o', 'value', '-s', 'LABEL', device])

def _probe_tool_label(fs_type, device):
	"""device's label from its filesystem's own tool (see _label_printed_raw); None for a filesystem with none in
	_LABEL_READERS, or without the tool."""
	reader = _LABEL_READERS.get(fs_type)
	return _label_printed_raw(reader + [device]) if reader and check_path(reader[0]) else None

def _partition_table_type(device):
	"""Partition table type of device from a low-level `blkid -p` probe ('gpt', 'dos', ...; '' when it finds
	none, which includes an ambivalent probe: see _no_partition_table)."""
	error_count = len(ERRORS)
	try:
		output = run_command_in_multicmd_with_path_check(['blkid', '-p', '-o', 'value', '-s', 'PTTYPE', device], quiet=True, extra_env=_C_LOCALE)
	finally:
		# blkid exits 2 when it finds nothing.
		del ERRORS[error_count:]
	return next((line.strip() for line in output if line.strip()), '')

def _no_partition_table(name):
	"""Why a disk on which _partition_table_type found nothing is refused. blkid also finds nothing when
	its probe is ambivalent: stale whole-disk RAID or filesystem signatures next to a GPT."""
	return (f'blkid found no partition table on {name} (if it is a GPT disk, stale whole-disk signatures may hide it: '
		f'check `wipefs -n {name}`)')

def read_disk_layout(device, name=None, pttype=None, fs_params=True):
	"""Fresh GPT + filesystem identity read of block device (name: the disk as messages call it, default device).

	Returns {'disk': {'guid', 'sector_size', 'size'}, 'parts': {number: {'type_guid',
	'unique_guid', 'name', 'attrs', 'size', 'fs_type', 'fs_uuid', 'fs_label', 'fs_params',
	'device'}}}. The partition caches are cleared first: loop device names are reused.
	pttype: the partition-table type the caller already probed (_partition_table_type), so it is not probed twice.
	The GPT is read with sgdisk alone, udev is then settled once (sgdisk's runs make it re-read the partition table),
	and each partition is probed once on its settled device (_probe_identity); fs_params False skips the mkfs-parameter
	probes ('fs_params' is then '': a verify read compares identity values only).
	Raises RuntimeError('Disk layout mismatch: ...') unless the disk has a GPT partition table:
	sgdisk reads an MBR disk as if it were GPT, and an identity change would convert it.
	"""
	name = name or device
	if pttype is None:
		pttype = _partition_table_type(device)
	if not pttype:
		raise RuntimeError(f'Disk layout mismatch: {_no_partition_table(name)}; disk patches support GPT disks only')
	if pttype != 'gpt':
		raise RuntimeError(f'Disk layout mismatch: {name} has no GPT partition table (found {pttype}); disk patches support GPT disks only')
	get_partition_infos.cache_clear()
	get_partition_details.cache_clear()
	# A node udev is still re-adding would be probed as empty, so udev is settled after the GPT is read, then every
	# node waited for: every sgdisk run, --print included, makes udev re-read the partition table (its watch sees a
	# close after a write-open), removing and re-adding the nodes a few ms after sgdisk exits.
	infos = get_partition_infos(device, identity=False)
	devices = _settle_partitions(device, [int(key) for key, info in infos.items() if 'disk_identifier' not in info])
	disk, parts = {}, {}
	for key, info in infos.items():
		if 'disk_identifier' in info:
			disk = {'guid': info['disk_identifier'], 'sector_size': info['sector_size'], 'size': info['size']}
			continue
		number = int(key)
		fs_type, fs_uuid, fs_label = _probe_identity(devices[number])
		params = probe_fs_params(devices[number], fs_type) if fs_params and fs_type and MIRROR_FS_PARAMS else {}
		parts[number] = {
			'type_guid': info['partition_guid_code'], 'unique_guid': info['unique_partition_guid'],
			'name': info['partition_name'], 'attrs': info['partition_attrs'], 'size': info['size'],
			'fs_type': fs_type, 'fs_uuid': fs_uuid, 'fs_label': fs_label,
			'fs_params': _fs_params_text(params), 'device': devices[number],
		}
	return {'disk': disk, 'parts': parts}

def _default_kind(part):
	"""'swap' for swap, 'fs' when blkid found a filesystem, else 'raw' (generation may downgrade fs to raw)."""
	if part['fs_type'] == 'swap':
		return 'swap'
	return 'fs' if part['fs_type'] else 'raw'

def compare_disk_layouts(old, new, kinds=None):
	"""(problems, rows): why a patch from old to new is impossible, and the disk.tsv rows.

	Partition numbers, type GUIDs, filesystem types and the sector size must match; a raw
	area must keep its size. kinds maps partition number -> 'fs' / 'swap' / 'raw'
	(default: _default_kind of the new partition).
	"""
	problems = []
	kinds = kinds or {}
	if old['disk'].get('sector_size') != new['disk'].get('sector_size'):
		problems.append(f"sector size {old['disk'].get('sector_size')} vs {new['disk'].get('sector_size')}")
	if sorted(old['parts']) != sorted(new['parts']):
		problems.append(f"partition numbers {sorted(old['parts'])} vs {sorted(new['parts'])}")
		return problems, []
	rows = [DiskRow('disk', '-', 'guid', str(old['disk'].get('guid', '')), str(new['disk'].get('guid', ''))),
		DiskRow('disk', '-', 'sector_size', str(old['disk'].get('sector_size', '')), str(new['disk'].get('sector_size', '')))]
	for number in sorted(new['parts']):
		old_part, new_part = old['parts'][number], new['parts'][number]
		kind = kinds.get(number) or _default_kind(new_part)
		for field in ('type_guid', 'fs_type'):
			if old_part[field] != new_part[field]:
				problems.append(f'partition {number} {field} {old_part[field]!r} vs {new_part[field]!r}')
		if kind == 'raw' and old_part['size'] != new_part['size']:
			problems.append(f"partition {number} is a raw area and its size changed ({old_part['size']} vs {new_part['size']})")
		rows.append(DiskRow('part', str(number), 'kind', kind, kind))
		for field in _PART_FIELDS[1:]:
			rows.append(DiskRow('part', str(number), field, str(old_part[field]), str(new_part[field])))
	return problems, rows

def match_target_layout(disk_rows, target):
	"""Why target cannot take a patch with these disk.tsv rows (empty when it matches its base)."""
	problems = []
	parts = {}
	for row in disk_rows:
		if row.kind == 'disk' and row.field == 'sector_size' and str(target['disk'].get('sector_size')) != row.old:
			problems.append(f"sector size {target['disk'].get('sector_size')}, patch expects {row.old}")
		elif row.kind == 'part':
			parts.setdefault(int(row.number), {})[row.field] = row
	if sorted(parts) != sorted(target['parts']):
		problems.append(f"partition numbers {sorted(target['parts'])}, patch expects {sorted(parts)}")
		return problems
	for number, fields in sorted(parts.items()):
		missing = [field for field in _PART_FIELDS if field not in fields]
		if missing:
			raise RuntimeError(f"Patch format error: the disk table lacks {', '.join(missing)} for partition {number}")
		part = target['parts'][number]
		for field in ('type_guid', 'fs_type'):
			if str(part[field]) != fields[field].old:
				problems.append(f'partition {number} {field} is {part[field]!r}, patch expects {fields[field].old!r}')
		if fields['kind'].old == 'raw' and str(part['size']) != fields['size'].old:
			problems.append(f"partition {number} is a raw area of size {part['size']}, patch expects {fields['size'].old}")
	return problems

_MBR_BOOTCODE_SIZE = 440
_AREA_CHUNK = 4 << 20

_BLKSSZGET = 0x1268
_BLKFLSBUF = 0x1261

def _logical_block_size(fd):
	"""fd's logical block size (BLKSSZGET); 4096 when it is not a block device or unknown, which suits every size."""
	try:
		import fcntl
		size = struct.unpack('i', fcntl.ioctl(fd, _BLKSSZGET, b'\0' * 4))[0]
	except (ImportError, OSError):
		return 4096
	return size if size > 0 else 4096

def _hash_area_direct(path, offset, length):
	"""sha256 of length bytes of path from offset, read past the page cache (O_DIRECT); None when O_DIRECT is refused.

	O_DIRECT needs the buffer, the file offset and the read size aligned to the logical block size: the reads cover
	the enclosing blocks into a page-aligned buffer (mmap), and only the requested bytes are hashed. Raises OSError
	when path ends before offset + length.
	"""
	flag = getattr(os, 'O_DIRECT', 0)
	if not flag:
		return None
	import mmap
	try:
		fd = os.open(path, os.O_RDONLY | flag | getattr(os, 'O_CLOEXEC', 0))
	except OSError as e:
		if e.errno == errno.EINVAL:
			return None
		raise
	buffer = None
	try:
		block = _logical_block_size(fd)
		chunk = max(block, _AREA_CHUNK - _AREA_CHUNK % block)
		buffer = mmap.mmap(-1, chunk)
		end = offset + length
		position = offset - offset % block
		digest = hashlib.sha256()
		while position < end:
			os.lseek(fd, position, os.SEEK_SET)
			try:
				count = os.readv(fd, [buffer])
			except OSError as e:
				if e.errno == errno.EINVAL and position == offset - offset % block:
					return None
				raise
			if count <= 0:
				break
			first, last = max(offset - position, 0), min(count, end - position)
			if last > first:
				with memoryview(buffer) as view:
					digest.update(view[first:last])
			position += count
		if position < end:
			raise OSError(errno.EIO, f'{path} ends before byte {end}')
		return digest.hexdigest()
	finally:
		if buffer is not None:
			buffer.close()
		os.close(fd)

def _drop_cached_pages(path):
	"""Ask the kernel to forget path's cached pages: BLKFLSBUF for a block device, then posix_fadvise DONTNEED."""
	try:
		fd = os.open(path, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
	except OSError:
		return
	try:
		try:
			import fcntl
			if stat.S_ISBLK(os.fstat(fd).st_mode):
				fcntl.ioctl(fd, _BLKFLSBUF, 0)
		except (ImportError, OSError):
			pass
		if hasattr(os, 'posix_fadvise'):
			try:
				os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
			except OSError:
				pass
	finally:
		os.close(fd)

def _hash_area(path, offset=0, length=None, direct=False):
	"""sha256 hex digest of length bytes of path from offset (to the end when length is None).

	direct (with a length): read past the page cache (_hash_area_direct), so a read-back sees what the device holds;
	where O_DIRECT is refused, the cached pages are dropped first (_drop_cached_pages) and the area read normally.
	Raises OSError when path ends before offset + length.
	"""
	if direct and length is not None:
		found = _hash_area_direct(path, offset, length)
		if found is not None:
			return found
		_drop_cached_pages(path)
	digest = hashlib.sha256()
	remaining = length
	with open(path, 'rb') as f:
		f.seek(offset)
		while remaining is None or remaining > 0:
			chunk = f.read(_AREA_CHUNK if remaining is None else min(_AREA_CHUNK, remaining))
			if not chunk:
				break
			digest.update(chunk)
			if remaining is not None:
				remaining -= len(chunk)
	if remaining:
		raise OSError(errno.EIO, f'{path} ends before byte {offset + length}')
	return digest.hexdigest()

def _copy_area(source, dest, offset, length):
	"""Copy length bytes of source from offset into the new file dest (fsync'd); returns their sha256."""
	digest = hashlib.sha256()
	remaining = length
	with open(source, 'rb') as src, open(dest, 'wb') as out:
		src.seek(offset)
		while remaining > 0:
			chunk = src.read(min(_AREA_CHUNK, remaining))
			if not chunk:
				raise OSError(errno.EIO, f'{source} ends before byte {offset + length}')
			out.write(chunk)
			digest.update(chunk)
			remaining -= len(chunk)
		out.flush()
		os.fsync(out.fileno())
	return digest.hexdigest()

def _write_area(target, payload, offset, length):
	"""Write the first length bytes of payload into target at offset, then fsync.

	Bytes of target outside [offset, offset + length) are left as they are (the MBR keeps its
	disk signature, partition entries and boot signature).
	"""
	remaining = length
	with open(payload, 'rb') as src, open(target, 'r+b') as out:
		out.seek(offset)
		while remaining > 0:
			chunk = src.read(min(_AREA_CHUNK, remaining))
			if not chunk:
				raise OSError(errno.EIO, f'{payload} is shorter than {length} bytes')
			out.write(chunk)
			remaining -= len(chunk)
		out.flush()
		os.fsync(out.fileno())

def _raw_payload_candidates(volume_roots, raw_file, size):
	"""Paths of raw_file on the volumes that are regular files inside their volume with the recorded size."""
	for volume_root in volume_roots:
		path = os.path.join(volume_root, raw_file)
		if (_inside_root(volume_root, path) and os.path.isfile(path) and not os.path.islink(path)
				and os.path.getsize(path) == size):
			yield path

def _raw_payload_present(volume_roots, raw_file, size):
	"""True when some volume holds raw_file with the recorded size (checked before anything is hashed; its content
	is checked by _raw_payload)."""
	return next(_raw_payload_candidates(volume_roots, raw_file, size), None) is not None

def _raw_payload(volume_roots, raw_file, new_sha, size):
	"""Path of raw_file on a volume when it is a regular file inside that volume with the recorded
	size and sha256; None when no volume holds an intact copy."""
	return next((path for path in _raw_payload_candidates(volume_roots, raw_file, size) if _hash_area(path) == new_sha), None)

def _plan_raw(old_sha, new_sha, found_sha):
	"""'skip' when the area already holds the new content, 'apply' when it holds the old, else 'conflict'."""
	if found_sha == new_sha:
		return 'skip'
	if found_sha == old_sha:
		return 'apply'
	return 'conflict'


def _unescape_mount(text):
	"""Undo the octal escapes (\\040 for a space, …) the kernel uses in mountinfo and /proc/swaps."""
	return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match.group(1), 8)), text)

def _mountinfo_entries(mountinfo_path='/proc/self/mountinfo'):
	"""Parsed mountinfo lines (an empty list when the file cannot be read), split as the kernel writes them: a line ends at a
	newline alone, a field at one space. Those two (a tab and a backslash too) are escaped in a mount's source and mount point;
	any other blank there is part of the name."""
	entries = []
	try:
		f = open(mountinfo_path, encoding='utf-8', errors='surrogateescape', newline='\n')
	except OSError:
		return entries
	with f:
		for line in f:
			fields = line.rstrip('\n').split(' ')
			if '-' not in fields or len(fields) < 7:
				continue
			try:
				separator = fields.index('-')
				major, _, minor = fields[2].partition(':')
				entries.append({
					'mount_id': int(fields[0]), 'parent_id': int(fields[1]),
					'devnum': (int(major), int(minor)), 'root': _unescape_mount(fields[3]),
					'mount_point': _unescape_mount(fields[4]), 'options': fields[5].split(','),
					'fstype': fields[separator + 1] if len(fields) > separator + 1 else '',
					'source': _unescape_mount(fields[separator + 2]) if len(fields) > separator + 2 else '',
					'super_options': fields[separator + 3].split(',') if len(fields) > separator + 3 else [],
				})
			except (ValueError, IndexError):
				continue
	return entries

def _device_number(device):
	"""(major, minor) of a block device node."""
	st = os.stat(device)
	return (os.major(st.st_rdev), os.minor(st.st_rdev))

def _entry_matches(entry, devnum, device):
	"""A mountinfo entry belongs to device: same device number, or (btrfs and other filesystems with
	anonymous device numbers) the same source device path. A FUSE mount by its number alone (fuseblk has its device's): its
	source is a name that whoever mounted it chose."""
	if entry['devnum'] == devnum:
		return True
	return (bool(device) and entry['source'].startswith('/') and not entry.get('fstype', '').startswith('fuse')
		and os.path.realpath(entry['source']) == os.path.realpath(device))

def _live_mount(devnum, entries, device=''):
	"""(mount point, read_only) of the visible mount (_hidden_mounts) that shows device's whole filesystem (root '/'), or
	(None, False)."""
	hidden = _hidden_mounts(entries)
	for index, entry in enumerate(entries):
		if index not in hidden and entry['root'] == '/' and _entry_matches(entry, devnum, device):
			return entry['mount_point'], 'ro' in entry['options']
	return None, False

def _is_mount_point(path):
	"""True when path is a mount point, including a bind of a filesystem that path's parent also shows.

	os.path.ismount compares st_dev with the parent, so it misses a bind mounted from the
	same filesystem the directory lives on; mountinfo does not.
	"""
	path = path.rstrip(os.sep) or os.sep
	if os.path.ismount(path):
		return True
	real = os.path.realpath(path)
	return any(entry['mount_point'] == real for entry in _mountinfo_entries())

def _mount_directory(mount_points):
	"""A new directory to mount an image or a partition on, added to mount_points. It lies in a directory of its own that only
	the runner can enter (mkdtemp's, 0700), which no mount covers: whatever the mounted filesystem holds, and whatever mode
	its root has, nobody but the runner and root reaches it while the run lasts. It has that directory's name: an exclude
	pattern is matched against the whole path of a file in a mounted source, so no word of hpcp's own may stand in it."""
	above = os.path.realpath(tempfile.mkdtemp())
	mount_point = os.path.join(above, os.path.basename(above))
	os.mkdir(mount_point)
	mount_points.append(mount_point)
	return mount_point

def _mount_directories(mount_points):
	"""mount_points, and the directory each lies in (_mount_directory: it has the same name): what this run leaves in a tree it
	lists."""
	points = [point.rstrip(os.sep) for point in mount_points]
	return points + [above for above, name in map(os.path.split, points) if os.path.basename(above) == name]

def _remove_mount_directory(mount_point):
	"""Remove a mount point of _mount_directory that nothing is mounted on, with the directory it lies in."""
	for directory in _mount_directories([mount_point]):
		os.rmdir(directory)

def _hidden_mounts(entries):
	"""Indexes (into entries) of the mounts path lookup does not reach, so the files at their mount point are not theirs.

	With mountinfo's ids: M is reached when its parent is not in the table, or is M itself (the kernel lists a
	namespace's root mount that way), or M is on a parent cycle (impossible on a real system; counted as reached, the
	side that never hides what may be visible). Else M is reached when its parent is reached and, if M is on another
	mount point than its parent, nothing else is stacked on the parent at the parent's mount point and no other child
	of the parent sits on M's mount point or a parent path of it below the parent's (a mount made over M's place).
	M is visible when it is reached and nothing is stacked on it at its own mount point. Resolved without recursion
	and with the children of each parent indexed by mount point (linear in the entries). An entry without ids (a
	test double) is never hidden and hides nothing."""
	def point(entry):
		return entry['mount_point'].rstrip(os.sep) or os.sep
	by_id = {entry['mount_id']: entry for entry in entries if 'mount_id' in entry}
	at = {}
	for entry in by_id.values():
		at.setdefault(entry['parent_id'], {}).setdefault(point(entry), []).append(entry)
	def covered(entry, parent):
		"""True when a mount made over entry's place sits on parent."""
		mounts = at.get(parent['mount_id'], {})
		parent_point = point(parent)
		if any(other is not entry and other is not parent for other in mounts.get(parent_point, ())):
			return True
		current = point(entry)
		while len(current) > len(parent_point) and current != os.path.dirname(current):
			if any(other is not entry for other in mounts.get(current, ())):
				return True
			current = os.path.dirname(current)
		return False
	memo = {}
	def reached(entry):
		chain, position, current = [], {}, entry
		while current['mount_id'] not in memo:
			position[current['mount_id']] = len(chain)
			chain.append(current)
			parent = by_id.get(current['parent_id'])
			if parent is None:
				memo[current['mount_id']] = True
				chain.pop()
				break
			if parent['mount_id'] in position:
				# A cycle (a self-parent included): every member from the parent on is reached.
				for node in chain[position[parent['mount_id']]:]:
					memo[node['mount_id']] = True
				del chain[position[parent['mount_id']]:]
				break
			current = parent
		for node in reversed(chain):
			parent = by_id[node['parent_id']]
			memo[node['mount_id']] = memo[parent['mount_id']] and (point(node) == point(parent) or not covered(node, parent))
		return memo[entry['mount_id']]
	hidden = set()
	for index, entry in enumerate(entries):
		if 'mount_id' not in entry:
			continue
		if not reached(entry) or any(other is not entry for other in at.get(entry['mount_id'], {}).get(point(entry), ())):
			hidden.add(index)
	return hidden

def _mount_scopes(path, entries):
	"""[(key prefix, fstype, source)] for path: first ('', ...) for the visible mount holding path's real path (the
	deepest), then one per visible mount below it, deepest last. A mount path lookup does not reach, or that another is
	stacked on, is left out (see _hidden_mounts), as on the system. fstype and source '' when no mount holds path.
	fstype is mountinfo's; see _scope_fs_type."""
	hidden = _hidden_mounts(entries)
	visible = [entry for index, entry in enumerate(entries) if index not in hidden]
	real = os.path.realpath(path)
	real_inside = real.rstrip(os.sep) + os.sep
	holder, depth, below = None, -1, []
	for entry in visible:
		inside = entry['mount_point'].rstrip(os.sep) + os.sep
		if real_inside.startswith(inside):
			if len(inside) >= depth:
				holder, depth = entry, len(inside)
		elif inside.startswith(real_inside):
			below.append((os.path.relpath(entry['mount_point'], real), entry['fstype'], entry.get('source', '')))
	below.sort(key=lambda scope: (scope[0].count('/'), scope[0]))
	own = ('', holder['fstype'], holder.get('source', '')) if holder else ('', '', '')
	return [own] + below

def _scope_fs_type(fs_type, source):
	"""fs_type, a fuseblk one (ntfs-3g, exFAT through FUSE) replaced by what its device holds (_probe_fs_type) when
	that is known. Probes only a block device, and only when asked: it may wake or stall a slow disk."""
	if (fs_type == 'fuseblk' or fs_type.startswith('fuseblk.')) and source.startswith('/dev/'):
		return _probe_fs_type(source) or fs_type
	return fs_type

def _rows_by_scope(rows, scopes):
	"""{key prefix: rows}: each row under the deepest scope prefix it lies in ('' for the target's own). Each row
	looks up its own name and parent names, deepest first, so the cost does not grow with the number of mounts."""
	prefixes = {prefix for prefix, _, _ in scopes if prefix}
	grouped = {}
	for row in rows:
		name = row.path.rstrip('/')
		while name and name not in prefixes:
			name = name.rpartition('/')[0]
		grouped.setdefault(name, []).append(row)
	return grouped

def _paths_on_fat(paths, root, entries):
	"""The paths (absolute, under root) on a FAT filesystem: root's own mount, or one mounted below it (_mount_scopes;
	hidden mounts left out). Each path looks up its own parent names, deepest first, as _rows_by_scope does. Paths may
	lie under root as given or under its real path (build_entry_map lists a symlinked root from its target)."""
	fat = {prefix: _is_fat(fs_type) for prefix, fs_type, _ in _mount_scopes(root, entries)}
	if not any(fat.values()):
		return set()
	roots = {os.path.abspath(root), os.path.realpath(root)}
	insides = [(top, top.rstrip(os.sep) + os.sep) for top in roots]
	result = set()
	for path in paths:
		name = ''
		for top, inside in insides:
			if path != top and path.startswith(inside):
				name = path[len(inside):].replace(os.sep, '/')
				break
		while name and name not in fat:
			name = name.rpartition('/')[0]
		if fat.get(name, False):
			result.add(path)
	return result

def _compare_metadata(roots, entries):
	"""False when any of roots sits on a filesystem whose modes and owners come from mount options (FAT, exFAT,
	NTFS): a single-filesystem patch between such trees compares content only (see states_equal)."""
	return all(_has_posix_metadata(_scope_fs_type(*_mount_scopes(root, entries)[0][1:])) for root in roots)

def _swap_devices(swaps_path='/proc/swaps'):
	"""Real paths of the active swap areas."""
	result = set()
	try:
		with open(swaps_path, encoding='utf-8', errors='surrogateescape') as f:
			next(f, None)
			for line in f:
				fields = line.split()
				if fields:
					result.add(os.path.realpath(_unescape_mount(fields[0])))
	except OSError:
		pass
	return result

def _partition_in_use(device, devnum, entries, swaps, sys_block_path='/sys/class/block'):
	"""Why device is in use ('' when it is not): mounted, active swap, or held by LVM / md / dm."""
	if any(_entry_matches(entry, devnum, device) for entry in entries):
		return 'mounted'
	if os.path.realpath(device) in swaps:
		return 'active swap'
	try:
		if os.listdir(os.path.join(sys_block_path, _sysfs_block_name(device), 'holders')):
			return 'held by another device'
	except OSError:
		pass
	return ''


_FAT_TYPES = ('fat32', 'fat16', 'fat12', 'fat', 'vfat', 'msdos')

def _is_fat(fs_type):
	"""True for the FAT family: local-time timestamps (the timezone tolerance) and full hashes (_FULL_HASH_MARK)."""
	return fs_type in _FAT_TYPES
# Filesystems whose file modes and owners come from mount options (umask=, uid=), not the disk.
_NO_POSIX_METADATA_TYPES = frozenset(_FAT_TYPES + ('exfat', 'ntfs', 'ntfs3'))
# Filesystems whose Linux drivers look names up case-insensitively (ntfs3 and ntfs-3g use the exact case;
# hfsplus folds case unless it is HFSX, and keeps owner, group and mode on disk).
_CASE_INSENSITIVE_TYPES = frozenset(_FAT_TYPES + ('exfat', 'hfs', 'hfsplus'))
def _has_posix_metadata(fs_type):
	"""False for a filesystem whose sections are compared and applied by content only."""
	return fs_type not in _NO_POSIX_METADATA_TYPES

def _is_hfsx(device):
	"""True when device holds case-sensitive HFSX: its HFS+ volume header signature (2 bytes at offset 1024) is 'HX'.
	False for 'H+' or an unreadable header."""
	try:
		with open(device, 'rb') as f:
			f.seek(1024)
			return f.read(2) == b'HX'
	except OSError:
		return False

def _has_case_insensitive_names(fs_type, device=''):
	"""True for a filesystem whose Linux driver looks names up case-insensitively: the FAT family, exFAT, HFS and
	HFS+, except case-sensitive HFSX (see _is_hfsx). Only a /dev/ path is read (a mount source such as 'none' would
	be opened relative to the working directory); an unreadable header counts as case-insensitive."""
	if fs_type not in _CASE_INSENSITIVE_TYPES:
		return False
	return not (fs_type == 'hfsplus' and device.startswith('/dev/') and _is_hfsx(device))

_IDENTITY_FIELDS = ('unique_guid', 'name', 'attrs', 'fs_uuid', 'fs_label')
IdentityChange = namedtuple('IdentityChange', 'number field current new')
# In a command's tool place, not a program: _run_identity_commands calls _write_fat_serial for it.
_FAT_SERIAL_WRITER = 'hpcp-write-fat-serial'

def _write_fat_serial(device, uuid):
	"""Set the volume ID of the FAT filesystem on device to uuid (blkid's XXXX-XXXX), as `fatlabel -i` does: dosfstools
	3.0.20 (EL7) and 4.1 (EL8) have no -i, so hpcp writes it on every system. Failures are reported (eprint), and
	the identity check after the write phase counts them.

	The ID is four little-endian bytes after the extended boot signature (0x28 or 0x29): at 39 on FAT12 and FAT16, at
	67 on FAT32, which is the layout with no 16-bit FAT size at 22. FAT32 repeats its boot sector in the reserved
	sectors, at the sector number at 50 (sector size at 11, reserved sectors at 14), and fsck.fat reports a copy that
	differs. Without the signature, those bytes are not a volume ID (DOS 3.x boot code starts there).
	"""
	if not re.fullmatch(r'[0-9A-Fa-f]{4}-?[0-9A-Fa-f]{4}', uuid):
		eprint(f'Identity change error: {uuid!r} is not a FAT volume ID (XXXX-XXXX); {device} is left as it is')
		return
	serial = struct.pack('<I', int(uuid.replace('-', ''), 16))
	try:
		fd = os.open(device, os.O_RDWR | getattr(os, 'O_CLOEXEC', 0))
		try:
			boot = os.pread(fd, 512, 0)
			fat32 = struct.unpack_from('<H', boot, 22)[0] == 0
			offset = 67 if fat32 else 39
			if boot[offset - 1] not in (0x28, 0x29):
				eprint(f'Identity change error: the FAT boot sector of {device} has no volume ID field (no extended boot signature); it is left as it is')
				return
			offsets = [offset]
			if fat32:
				sector_size, reserved = struct.unpack_from('<H', boot, 11)[0], struct.unpack_from('<H', boot, 14)[0]
				backup = struct.unpack_from('<H', boot, 50)[0]
				if 0 < backup < reserved:
					offsets.append(backup * sector_size + offset)
			for place in offsets:
				os.pwrite(fd, serial, place)
			os.fsync(fd)
		finally:
			os.close(fd)
	except OSError as e:
		eprint(f'Identity change error: cannot write the FAT volume ID of {device}: {e.strerror}')

def _fs_identity_commands(fs_type, device, uuid=None, label=None):
	"""argv lists that set a filesystem's UUID and / or label on an unmounted device.

	uuid / label None leave the value alone; label '' clears it. Returns None when fs_type
	cannot have a requested value set without recreating it, or its tool cannot be given it. dd mode's delayed UUID
	commands (write_partition_info) come from this table too; a FAT volume ID is never one of them
	(mkfs.vfat -i sets it there), and only _run_identity_commands knows _FAT_SERIAL_WRITER.
	"""
	if fs_type == 'xfs' and "'" in (uuid or '') + (label or ''):
		# xfs_admin takes no apostrophe in a value; the other tools do.
		return None
	commands = []
	if uuid:
		if fs_type in ('ext2', 'ext3', 'ext4'):
			# tune2fs -U on a metadata_csum filesystem refuses unless it was freshly checked.
			commands += [_FS_FIX_COMMANDS[fs_type] + [device], ['tune2fs', '-U', uuid, device]]
		elif fs_type == 'xfs':
			commands.append(['xfs_admin', '-U', uuid, device])
		elif fs_type == 'btrfs':
			commands.append(['btrfstune', '-f', '-U', uuid, device])
		elif fs_type in _FAT_TYPES:
			commands.append([_FAT_SERIAL_WRITER, device, uuid])
		elif fs_type == 'exfat':
			# exfatlabel -i takes the serial as 0xXXXXXXXX; blkid shows it as XXXX-XXXX ("invalid serial number").
			commands.append(['exfatlabel', '-i', device, '0x' + uuid.replace('-', '')])
		elif fs_type == 'udf':
			commands.append(['udflabel', '--uuid', uuid, device])
		elif fs_type == 'jfs':
			commands.append(['jfs_tune', '-U', uuid, device])
		elif fs_type == 'reiserfs':
			commands.append(['reiserfstune', '-u', uuid, device])
		elif fs_type == 'swap':
			commands.append(['swaplabel', '-U', uuid, device])
		else:
			return None
	if label is not None:
		if fs_type in ('ext2', 'ext3', 'ext4'):
			commands.append(['e2label', device, label])
		elif fs_type == 'xfs':
			commands.append(['xfs_admin', '-L', label or '--', device])
		elif fs_type == 'btrfs':
			commands.append(['btrfs', 'filesystem', 'label', device, label])
		elif fs_type in _FAT_TYPES:
			commands.append(['fatlabel', device, label])
		elif fs_type == 'exfat':
			commands.append(['exfatlabel', device, label])
		elif fs_type == 'ntfs':
			commands.append(['ntfslabel', device, label])
		elif fs_type == 'f2fs':
			commands.append(['f2fslabel', device, label])
		elif fs_type == 'udf':
			commands.append(['udflabel', device, label])
		elif fs_type == 'jfs':
			commands.append(['jfs_tune', '-L', label, device])
		elif fs_type == 'reiserfs':
			commands.append(['reiserfstune', '-l', label, device])
		elif fs_type == 'swap':
			commands.append(['swaplabel', '-L', label, device])
		else:
			return None
	return commands

def _gpt_identity_commands(disk, number=None, unique_guid=None, name=None, attrs=None, disk_guid=None):
	"""sgdisk argv lists for a partition's unique GUID / name / attributes and the disk GUID."""
	commands = []
	if disk_guid:
		commands.append(['sgdisk', f'--disk-guid={disk_guid}', disk])
	if number is not None:
		if unique_guid:
			commands.append(['sgdisk', f'--partition-guid={number}:{unique_guid}', disk])
		if name is not None:
			commands.append(['sgdisk', f'--change-name={number}:{name}', disk])
		if attrs:
			commands.append(['sgdisk', f'--attributes={number}:=:{attrs}', disk])
	return commands

def _plan_identity(disk_rows, layout, in_use):
	"""Identity values the patch changes on this target: (changes, refusals, warnings).

	Values already new are skipped (re-runs). A target value that differs from the patch
	base is a warning, not a conflict: node identities may legitimately differ. A change on
	a partition that is in use is a refusal. The disk GUID only rewrites the GPT headers and
	is changed even on a live disk. Raw areas carry their own filesystem identity.
	"""
	kinds = {row.number: row.new for row in disk_rows if row.kind == 'part' and row.field == 'kind'}
	changes, refusals, warnings = [], [], []
	for row in disk_rows:
		if row.kind == 'disk':
			if row.field != 'guid':
				continue
			number, current = None, str(layout['disk'].get('guid', ''))
		else:
			if row.field not in _IDENTITY_FIELDS:
				continue
			if kinds.get(row.number) == 'raw' and row.field in ('fs_uuid', 'fs_label'):
				continue
			number = int(row.number)
			current = str(layout['parts'][number][row.field])
		if row.old == row.new or current == row.new:
			continue
		where = 'disk' if number is None else f'partition {number}'
		if current != row.old:
			warnings.append(f'{where} {row.field} is {current!r}, the patch base had {row.old!r}; setting {row.new!r}')
		if number is not None and in_use.get(number):
			refusals.append(f'partition {number} is {in_use[number]} and its {row.field} changes')
		changes.append(IdentityChange(number, row.field, current, row.new))
	return changes, refusals, warnings

def _identity_command_list(changes, layout, disk_device):
	"""(commands, unsupported) for planned identity changes.

	Filesystem UUID / label commands come first (per partition, UUID before label), then GPT
	and disk GUID commands. unsupported lists (number, fields, text) that cannot be set.
	"""
	fs_fields, gpt_commands = {}, []
	for change in changes:
		if change.number is None:
			gpt_commands += _gpt_identity_commands(disk_device, disk_guid=change.new)
		elif change.field in ('fs_uuid', 'fs_label'):
			fs_fields.setdefault(change.number, {})[change.field] = change.new
		else:
			gpt_commands += _gpt_identity_commands(disk_device, number=change.number, **{change.field: change.new})
	commands, unsupported = [], []
	for number, fields in sorted(fs_fields.items()):
		part = layout['parts'][number]
		fs_commands = _fs_identity_commands(part['fs_type'], part['device'], uuid=fields.get('fs_uuid'), label=fields.get('fs_label'))
		if fs_commands is None:
			names = tuple(sorted(fields))
			unsupported.append((number, names, f"partition {number} ({part['fs_type'] or 'unknown'}) cannot have its {' / '.join(names)} set"))
		else:
			commands += fs_commands
	return commands + gpt_commands, unsupported


def _attach_disk(path, read_only, loop_devices):
	"""Block device for path: itself when it is one, else a loop device over the disk-image file."""
	path = os.path.abspath(path)
	if pathlib.Path(path).resolve().is_block_device():
		return os.path.realpath(path)
	if not os.path.isfile(path):
		raise RuntimeError(f'Invalid arguments: {path} is not a block device or a disk image file')
	loop_device = create_loop_device(path, read_only=read_only)
	loop_devices.append(loop_device)
	return loop_device

def _release_mount(mount_point, mount_points):
	"""Unmount one of this run's temp mounts and remove its directory (clean_up handles anything left)."""
	path = mount_point.rstrip(os.sep)
	if _is_mount_point(path):
		run_command_in_multicmd_with_path_check(['umount', path], strict=False)
	if not _is_mount_point(path):
		try:
			_remove_mount_directory(path)
		except OSError:
			pass
		if path in mount_points:
			mount_points.remove(path)

def _mount_partition(device, read_only, mount_points):
	"""Mount point (with a trailing separator) showing exactly device's filesystem, or None.

	A partition that is already mounted is bind-mounted (non-recursively) from its live mount,
	so filesystems mounted below it stay out of view; otherwise it is mounted directly
	(read-only with _ro_mount_options). The mounts are read here, not when the run began: hashing raw areas can
	take hours, and a partition unmounted meanwhile is mounted directly. Nothing is recorded in ERRORS: a partition
	the kernel cannot mount is an expected answer, and the caller decides what it means.
	"""
	live, _ = _live_mount(_device_number(device), _mountinfo_entries(), device)
	mount_point = _mount_directory(mount_points)
	error_count = len(ERRORS)
	if live:
		run_command_in_multicmd_with_path_check(['mount', '--bind', live, mount_point], quiet=True)
		if _is_mount_point(mount_point):
			# Private, so mounts made later under the live filesystem do not propagate into this bind.
			run_command_in_multicmd_with_path_check(['mount', '--make-private', mount_point], quiet=True)
		if read_only and _is_mount_point(mount_point):
			# Best effort: generation only reads through this bind mount.
			run_command_in_multicmd_with_path_check(['mount', '-o', 'remount,bind,ro', mount_point], quiet=True)
	elif read_only:
		run_command_in_multicmd_with_path_check(['mount', '-o', _ro_mount_options(device), device, mount_point], quiet=True)
	else:
		run_command_in_multicmd_with_path_check(_rw_mount_command(device, mount_point), quiet=True)
	del ERRORS[error_count:]
	if not _is_mount_point(mount_point):
		_release_mount(mount_point, mount_points)
		return None
	return mount_point + os.sep

def _live_excludes(root, device, paths, entries):
	"""Rooted exclude patterns (see _rooted_excludes) for the paths (this run's mount points and input disk images)
	that a live mount of device shows, as they lie in what hpcp's own mount of device at root shows.

	A live mount M of the device may show the whole filesystem, a btrfs subvolume (Fedora mounts / from subvolume
	root) or a bound directory: its mountinfo root R says which. A path P below M is R + P's path below M in the
	filesystem's own terms, mapped through the visible mount that holds it (the deepest mount point above it, of any
	device; hpcp's own mount is not recursive, so a path another mount holds is not on this device); it is excluded as its path below the root R0 hpcp's own mount shows (mountinfo root of
	root's mount), when it lies there. Entries of other devices, hpcp's own mount and this run's other mounts (the
	paths themselves) are not live mounts. Empty when root is not a mount point in entries."""
	root_real = os.path.realpath(root)
	own = next((entry for entry in entries if entry['mount_point'] == root_real), None)
	if own is None or not device:
		return set()
	own_root = own['root']
	devnum = _device_number(device)
	reals = [os.path.realpath(path) for path in paths]
	skip = set(reals) | {root_real}
	hidden = _hidden_mounts(entries)
	visible = [entry for index, entry in enumerate(entries) if index not in hidden]
	patterns = set()
	for real in reals:
		# The visible mount that holds the path (the deepest; any device): hpcp's own mount is not recursive, so a path
		# held by another mount is not on this device, and one held by a bind over a directory is that bind's.
		holder, depth = None, -1
		for entry in visible:
			inside = entry['mount_point'].rstrip(os.sep) + os.sep
			if real.startswith(inside) and len(inside) >= depth:
				holder, depth = entry, len(inside)
		if holder is None or holder['mount_point'] in skip or not _entry_matches(holder, devnum, device):
			continue
		inside = os.path.normpath(os.path.join(holder['root'], os.path.relpath(real, holder['mount_point'])))
		if own_root != os.sep and not inside.startswith(own_root.rstrip(os.sep) + os.sep):
			continue
		patterns.add(glob.escape(os.sep + os.path.relpath(inside, own_root)))
	return patterns

def _partition_changes(new_root, old_root, mount_points, devices, exclude, full_hash, max_workers, parallel_file_listing,
		input_files=(), metadata=True, fat=False, scan=None):
	"""Change rows of one filesystem partition (root to root; lost+found, this run's mounts and
	its input disk-image files left out). exclude is matched against '/' + the path inside the partition's filesystem
	(build_rooted_maps). metadata False: content-only rows (see states_equal).
	fat: a FAT section, its files hashed in full (see compute_changes).
	devices: (new device, old device) of the partition, whose live mounts may show this run's paths (see _live_excludes); () when there are none.
	scan: compute_changes' scan dict (see _rows_to_recheck).
	Names are compared by exact case in every section: a case-only rename is a delete plus an add."""
	internal = _inside_excludes(_mount_directories(mount_points), (new_root, old_root))
	# A live mount of the partition (the whole filesystem, a btrfs subvolume or a bound directory) holds the (empty)
	# directories of this run's other temp mount points, and may hold the disk images this run compares (the old
	# golden image on the new golden). mountinfo is read now: hpcp's own mounts of both sides exist.
	entries = _mountinfo_entries() if devices else []
	for root, device in zip((new_root, old_root), devices):
		internal |= _live_excludes(root, device, _mount_directories(mount_points) + list(input_files), entries)
	new_map, base_map = build_rooted_maps(new_root, old_root, frozenset(exclude or ()) | internal, max_workers, parallel_file_listing)
	new_map, base_map = _drop_lost_found(new_map), _drop_lost_found(base_map)
	if any(_is_reserved_key(key) for key in new_map):
		raise RuntimeError(f'Diff image error: {new_root} contains {DIFF_DIR_NAME}, which hpcp reserves for patch metadata')
	fat_paths = frozenset(new_map.values()) | frozenset(base_map.values()) if fat else frozenset()
	rows = compute_changes(new_map, base_map, full_hash=full_hash, max_workers=max_workers, metadata=metadata, fat_paths=fat_paths, scan=scan)
	_validate_patch_rows(rows)
	return rows

def _refuse_raw_in_use(number, disks, entries, swaps):
	"""Raise 'Disk in use' when partition number, to be compared as a raw area, is in use on any
	of disks ([(name, layout)]): a raw area that changes while it is hashed and copied fails late,
	after a full copy. Swap partitions are identity-only and never come here."""
	for name, layout in disks:
		device = layout['parts'][number]['device']
		reason = _partition_in_use(device, _device_number(device), entries, swaps)
		if reason:
			raise RuntimeError(f'Disk in use: partition {number} of {name} is {reason}; a raw area cannot be copied while it is in use; generate from an offline copy')

def _is_identity_change(row, kinds):
	"""A disk.tsv row whose value the patch would set on a target."""
	if row.old == row.new:
		return False
	if row.kind == 'disk':
		return row.field == 'guid'
	if row.field not in _IDENTITY_FIELDS:
		return False
	return not (kinds.get(int(row.number)) == 'raw' and row.field in ('fs_uuid', 'fs_label'))

def make_disk_patch_meta(sections, raws, new_name, base_name, full_hash=False):
	"""Manifest fields for a disk patch; sections = [(number, rows)], raws = [(name, file, old, new, size)]."""
	meta = make_patch_meta([row for _, rows in sections for row in rows], new_name, base_name, 'disk', full_hash)
	# Version 3 when a section's rows carry the full-hash mark (see make_patch_meta), else the disk version 2.
	if meta['format_version'] != _FULL_HASH_FORMAT_VERSION:
		meta['format_version'] = _DISK_FORMAT_VERSION
	meta['sections'] = [(f'part{number}', f'part{number}', f'part{number}.changes.tsv') for number, _ in sections]
	meta['raws'] = list(raws)
	meta['disk'] = 'disk.tsv'
	meta['raw_bytes'] = sum(raw[4] for raw in raws)
	return meta

def write_disk_patch_metadata(volume_roots, sections, disk_rows, meta):
	"""Write every change list and disk.tsv on every volume first, then each volume's manifest (volume k/n)."""
	total = len(volume_roots)
	for volume_root in volume_roots:
		diff_dir = os.path.join(volume_root, DIFF_DIR_NAME)
		_makedirs(diff_dir, exist_ok=True)
		for number, rows in sections:
			write_changes(os.path.join(diff_dir, f'part{number}.changes.tsv'), rows)
		write_disk_tsv(os.path.join(diff_dir, meta['disk']), disk_rows)
	for index, volume_root in enumerate(volume_roots, start=1):
		volume_meta = dict(meta)
		volume_meta['volume'] = f'{index}/{total}'
		write_manifest(os.path.join(volume_root, DIFF_DIR_NAME, 'manifest'), volume_meta)

def _store_raw(volume_roots, raw_file, device, size, new_sha):
	"""Copy a raw area (the first size bytes of device) into raw_file on a volume with room."""
	for volume_root in volume_roots:
		if shutil.disk_usage(volume_root).free > size + (1 << 20):
			dest = os.path.join(volume_root, raw_file)
			_makedirs(os.path.dirname(dest), exist_ok=True)
			if _copy_area(device, dest, 0, size) != new_sha:
				raise RuntimeError(f'Raw area error: {raw_file} changed while it was copied; patch metadata not written')
			return dest
	raise RuntimeError(f'Diff image error: no patch volume has room for {raw_file} ({format_bytes(size)}B); use a larger -dis')

def _check_raw_fits_a_volume(raw_sizes, init_size, dest_image_size):
	"""Raise 'Diff image error: ...' when the patch needs more than one volume (_plan_dest_images for init_size)
	and its largest raw area, which must fit whole in one volume, is larger than one volume's usable space."""
	if not raw_sizes:
		return
	count, volume_size = _plan_dest_images(init_size, dest_image_size)
	largest_raw = max(raw_sizes)
	# Same usable-space estimate as _plan_dest_images uses for split volumes.
	if count > 1 and largest_raw > int(volume_size * 0.90) - (16 << 20):
		needed = _align_up(int((largest_raw + (16 << 20)) / 0.90) + 1)
		# Whole MiB, rounded up, in a form the -dis parser reads exactly ('M' alone is 10^6 bytes).
		needed_mib = (needed + (1 << 20) - 1) >> 20
		raise RuntimeError(f'Diff image error: a raw area of {format_bytes(largest_raw)}B must fit in one patch volume; use -dis {needed_mib}MiB or larger')

def process_get_disk_diff_image(src_paths, dest_paths, output, mount_points, loop_devices, exclude=None,
		full_hash=False, dest_image_size=0, max_workers=multiprocessing.cpu_count(), parallel_file_listing=False, verbose=False):
	"""Write a disk patch image that turns a disk laid out like the old disk (-d) into the new disk.

	Both disks are GPT block devices or disk-image files and are only read. Returns the
	patch path, or None when the disks do not differ (no image is created).
	"""
	_refuse_root_exclude(exclude)
	sources, bases = _path_words(src_paths), _path_words(dest_paths)
	if len(sources) != 1 or len(bases) != 1:
		raise RuntimeError(f'Invalid arguments: -dd -diff needs exactly one new disk and one old disk (-d), got {src_paths} and {dest_paths}')
	new_name, base_name = os.path.basename(sources[0]), os.path.basename(bases[0])
	if not output or output == 'auto':
		output = f'DIFF_{new_name}_TO_{base_name}_{int(time.time())}.img'
	output = os.path.abspath(output)
	if os.path.lexists(output):
		raise RuntimeError(f'Diff image error: output {output} already exists')
	new_disk = _attach_disk(sources[0], True, loop_devices)
	old_disk = _attach_disk(bases[0], True, loop_devices)
	new_layout, old_layout = read_disk_layout(new_disk, name=sources[0]), read_disk_layout(old_disk, name=bases[0])
	problems, _ = compare_disk_layouts(old_layout, new_layout)
	if problems:
		raise RuntimeError('Disk layout mismatch: ' + '; '.join(problems) + '; re-clone instead')
	# Disk-image files (not block devices) that may lie on a live partition being compared.
	input_files = [os.path.realpath(path) for path in (sources[0], bases[0]) if os.path.isfile(path)]
	entries = _mountinfo_entries()
	swaps = _swap_devices()
	disks = ((sources[0], new_layout), (bases[0], old_layout))
	for number in sorted(new_layout['parts']):
		if _default_kind(new_layout['parts'][number]) == 'raw':
			_refuse_raw_in_use(number, disks, entries, swaps)
	kinds, sections, raws = {}, [], []

	def add_raw(number):
		"""Hash partition number's area on both disks; a changed one becomes a raw entry."""
		new_part, old_part = new_layout['parts'][number], old_layout['parts'][number]
		if new_part['size'] != old_part['size']:
			raise RuntimeError(f"Disk layout mismatch: partition {number} is a raw area and its size changed ({old_part['size']} vs {new_part['size']}); re-clone instead")
		old_sha, new_sha = _hash_area(old_part['device'], 0, old_part['size']), _hash_area(new_part['device'], 0, new_part['size'])
		if old_sha != new_sha:
			raws.append((f'part{number}', new_part['device'], new_part['size'], old_sha, new_sha))

	numbers = sorted(new_layout['parts'])
	raw_numbers = [number for number in numbers if _default_kind(new_layout['parts'][number]) == 'raw']
	# Raw areas first, before any filesystem section is diffed (compare_disk_layouts already refused one whose size
	# changed, before anything was hashed): an area too large for -dis is refused before the sections' file diffs when
	# the raw areas alone force more than one volume (otherwise below, once the sections' payload is known).
	for number in raw_numbers:
		add_raw(number)
		kinds[number] = 'raw'
	_check_raw_fits_a_volume([raw[2] for raw in raws], sum(_align_up(raw[2]) for raw in raws) + 64 * 1024, dest_image_size)
	for number in numbers:
		if number in kinds:
			continue
		new_part, old_part = new_layout['parts'][number], old_layout['parts'][number]
		kind = _default_kind(new_part)
		if kind == 'fs':
			new_root = _mount_partition(new_part['device'], True, mount_points)
			old_root = _mount_partition(old_part['device'], True, mount_points)
			if new_root and old_root:
				scan = {}
				rows = _partition_changes(new_root, old_root, mount_points, (new_part['device'], old_part['device']), exclude, full_hash, max_workers, parallel_file_listing,
					input_files, metadata=_has_posix_metadata(new_part['fs_type']),
					fat=_is_fat(new_part['fs_type']) or _is_fat(old_part['fs_type']), scan=scan)
				_release_mount(old_root, mount_points)
				if rows:
					# Kept mounted: its payload is copied once the patch image exists.
					sections.append((number, new_root, rows, scan))
				else:
					_release_mount(new_root, mount_points)
			else:
				for root in (new_root, old_root):
					if root:
						_release_mount(root, mount_points)
				failed = ' and '.join(side for side, root in (('new', new_root), ('old', old_root)) if not root)
				print(f"Warning: partition {number} ({new_part['fs_type']}) could not be mounted on the {failed} side; comparing it as a raw area", file=sys.stderr)
				_refuse_raw_in_use(number, disks, _mountinfo_entries(), _swap_devices())
				kind = 'raw'
				add_raw(number)
		kinds[number] = kind
	# Fallback raw areas were added after the up-front ones; keep the raws in partition order.
	raws.sort(key=lambda raw: int(raw[0][4:]))
	old_mbr, new_mbr = _hash_area(old_disk, 0, _MBR_BOOTCODE_SIZE), _hash_area(new_disk, 0, _MBR_BOOTCODE_SIZE)
	if old_mbr != new_mbr:
		raws.append(('mbr', new_disk, _MBR_BOOTCODE_SIZE, old_mbr, new_mbr))
	_, disk_rows = compare_disk_layouts(old_layout, new_layout, kinds)
	for row in disk_rows:
		if row.field == 'fs_params' and row.old != row.new:
			print(f"Warning: partition {row.number} was created with different mkfs parameters ({row.old} -> {row.new}); a patch cannot change them", file=sys.stderr)
	identity = [row for row in disk_rows if _is_identity_change(row, kinds)]
	raw_entries = [(name, 'raw/mbr-bootcode.bin' if name == 'mbr' else f'raw/{name}.img', old_sha, new_sha, size)
		for name, _, size, old_sha, new_sha in raws]
	section_rows = [(number, rows) for number, _, rows, _ in sections]
	meta = make_disk_patch_meta(section_rows, raw_entries, new_name, base_name, full_hash)
	print(f"Disk changes: {len(sections)} filesystem section(s), {len(raws)} raw area(s), {len(identity)} identity value(s); "
		f"{meta['added']} added, {meta['modified']} modified, {meta['deleted']} deleted; "
		f"payload {format_bytes(meta['payload_bytes'])}B, raw {format_bytes(meta['raw_bytes'])}B")
	if not sections and not raws and not identity:
		print(f"No differences between {sources[0]} and {bases[0]}; no patch image created.")
		return None
	init_size = (sum(_payload_allocation(rows) for _, rows in section_rows) + sum(_align_up(raw[2]) for raw in raws)
		+ 64 * 1024 * (len(sections) + 1))
	count, volume_size = _plan_dest_images(init_size, dest_image_size)
	# Again with every section's payload: sections can force the split the raw areas alone did not.
	_check_raw_fits_a_volume([raw[2] for raw in raws], init_size, dest_image_size)
	if os.geteuid() != 0:
		print("Warning: creating a patch image usually needs root privileges (loop devices, mkfs, mount)", file=sys.stderr)
	target_mount_point = _mount_directory(mount_points)
	_claim_volume_names(output, count)
	volume_roots = create_image(output, target_mount_point, loop_devices, [], mount_points, max_workers=max_workers,
		dest_image_size=dest_image_size, init_size=init_size)
	# Raw areas first, largest first: each must fit whole in one volume, and section payloads
	# copied before them would fill the first volume.
	for (name, device, size, old_sha, new_sha), entry in sorted(zip(raws, raw_entries), key=lambda pair: (-pair[0][2], pair[0][0])):
		_store_raw(volume_roots, entry[1], device, size, new_sha)
	for number, new_root, rows, scan in sections:
		section_roots = [os.path.join(volume_root, f'part{number}') for volume_root in volume_roots]
		for root in section_roots:
			_makedirs(root, exist_ok=True)
		_build_payload(rows, new_root, section_roots, max_workers, verbose, _payload_bytes(rows), full_hash, scan=scan)
	write_disk_patch_metadata(volume_roots, section_rows, disk_rows, meta)
	extra = f" (+{len(volume_roots) - 1} more volume(s))" if len(volume_roots) > 1 else ''
	print(f"Disk patch image written to {output}{extra}")
	return output

def _check_disk_entries(meta, disk_rows):
	"""Raise RuntimeError('Patch format error: ...') unless the manifest's sections and raw areas
	agree with disk.tsv.

	Patch images are untrusted input: a section must be a partition of kind fs, a raw partition
	area a partition of kind raw of exactly its recorded size, and the mbr area exactly the boot
	code (a longer one would write into the partition table). No partition may change its kind.
	"""
	parts = {}
	for row in disk_rows:
		if row.kind == 'part':
			parts.setdefault(row.number, {})[row.field] = row
	for number, fields in sorted(parts.items(), key=lambda item: int(item[0])):
		kind = fields.get('kind')
		if kind is not None and kind.old != kind.new:
			raise RuntimeError(f'Patch format error: the disk table changes the kind of partition {number} ({kind.old} -> {kind.new})')

	def partition(entry, name, wanted, label):
		"""disk.tsv fields of the partition entry name refers to, which must be of kind wanted."""
		number = name[len('part'):]
		if number not in parts:
			raise RuntimeError(f'Patch format error: {entry} {name} is for partition {number}, which the disk table does not list')
		kind = parts[number]['kind'].old if 'kind' in parts[number] else 'no kind'
		if kind != wanted:
			raise RuntimeError(f'Patch format error: {entry} {name} is for partition {number}, which the disk table records as {kind}, not {label}')
		return number, parts[number]

	for name, _, _ in meta['sections']:
		partition('section', name, 'fs', 'a filesystem')
	for name, _, _, _, size in meta['raws']:
		if name == 'mbr':
			if size != _MBR_BOOTCODE_SIZE:
				raise RuntimeError(f'Patch format error: raw area mbr is {size} bytes; the MBR boot code area is {_MBR_BOOTCODE_SIZE} bytes')
			continue
		number, fields = partition('raw area', name, 'raw', 'a raw area')
		recorded = fields['size'].old if 'size' in fields else 'no size'
		if str(size) != recorded or 'size' in fields and fields['size'].new != recorded:
			raise RuntimeError(f'Patch format error: raw area {name} is {size} bytes; the disk table records {recorded} for partition {number}')

def _loops_of(image):
	"""The loop devices image (a file) is attached to."""
	error_count = len(ERRORS)
	try:
		output = run_command_in_multicmd_with_path_check(['losetup', '-j', os.path.join(os.curdir, image)], quiet=True, extra_env=_C_LOCALE)
	finally:
		del ERRORS[error_count:]
	return [loop for loop in (line.partition(':')[0].strip() for line in output) if loop]

def _refuse_if_image_in_use(image, timeout=5):
	"""Refuse an image file this run would write that is attached to a loop device already (a mount of it, a run still going or
	killed, this run's own source).

	A second read-write loop over the same file would leave the first one's page cache stale, a filesystem mounted through
	both is lost, and swap or a dm/LVM/md holder on the first one would not be seen as in use. Neither the kernel nor losetup
	refuses it. One detached just now stays attached for as long as udev still reads it, so it is asked again for up to
	timeout seconds (on an idle VM half of them were still there at the first look, for 0.03 s at most; 5 s is for a host
	under load).
	"""
	deadline = time.time() + timeout
	while True:
		loops = _loops_of(image)
		if not loops:
			return
		if time.time() >= deadline:
			raise RuntimeError(f'Disk in use: {image} is attached as {loops[0]}; nothing written: detach it once nothing uses it '
				f'(losetup -d {loops[0]}), or name {loops[0]} in its place')
		_udev_settle()
		time.sleep(0.1)

def _refuse_dd_destination(source, dest_path):
	"""Refuse a -dd destination this run could only destroy, before anything of it is written: the source itself (under any
	name, a loop device it is attached to, or one of the two a partition of the other), and a disk or an image in use. The
	kernel answers for a disk's partitions, as it does for mkfs, which comes only after the partition table is gone
	(_exclusive_open)."""
	if not os.path.exists(dest_path):
		return
	def is_disk(path):
		return pathlib.Path(path).resolve().is_block_device()
	def nodes(path):
		"""The nodes of a disk and of its partitions, or of those an image file is attached to. (A file has none of its own: sysfs
		would be asked by its base name, and the image of a disk may bear that disk's.)"""
		return {node for disk in ([path] if is_disk(path) else _loops_of(path)) for node in (os.path.realpath(disk), *_partition_devices(disk).values())}
	if not is_disk(dest_path):
		if os.path.samefile(source, dest_path):
			raise RuntimeError(f'Invalid arguments: the destination {dest_path} is the source; nothing written')
		_refuse_if_image_in_use(dest_path)
		return
	if nodes(source) & nodes(dest_path):
		raise RuntimeError(f'Invalid arguments: the destination {dest_path} and the source {source} are one disk; nothing written')
	held = []
	for device in get_partitions(dest_path) or [dest_path]:
		try:
			os.close(_exclusive_open(device))
		except OSError as e:
			if e.errno == errno.EBUSY:  # any other error is sgdisk's or mkfs's to say
				held.append(device)
	if held:
		raise RuntimeError(f"Disk in use: {', '.join(held)} {'is' if len(held) == 1 else 'are'} mounted, active swap or held (LVM, md, dm), "
			'in this or another mount namespace; nothing written')

_BLKRRPART = 0x125f
# Identity tools that fail while hpcp holds their partition O_EXCL (found by
# test_identity_tools_work_while_the_partition_is_held); they run with that partition's hold dropped.
_TOOLS_NEEDING_EXCLUSIVE = frozenset(('e2fsck', 'btrfstune', 'btrfs', 'exfatlabel', 'udflabel', 'f2fslabel'))

class DiskHoldError(OSError):
	"""The write phase could not lock the disk or hold a partition (see _disk_write_hold)."""

def _exclusive_open(device):
	"""A read-only O_EXCL descriptor of block device device. Raises OSError (EBUSY) when it is mounted, active swap or
	held (LVM, md, dm, another exclusive opener) in any mount namespace: the kernel answers for all of them."""
	return os.open(device, os.O_RDONLY | os.O_EXCL | getattr(os, 'O_CLOEXEC', 0))

def _exclusive_refusals(devices):
	"""'partition N is ...' for each {number: device} that cannot be opened exclusively right now (opened, then
	closed at once)."""
	refusals = []
	for number, device in sorted(devices.items()):
		try:
			os.close(_exclusive_open(device))
		except OSError as e:
			if e.errno == errno.EBUSY:
				refusals.append(f'partition {number} is mounted, active swap or held (LVM, md, dm), in this or another mount namespace')
			else:
				refusals.append(f'partition {number} cannot be opened exclusively ({e.strerror})')
	return refusals

def _write_phase_devices(raws, changes, layout, skipped_identity):
	"""{number: device} of the partitions the write phase may write: every raw partition with an entry in the patch
	(raws: the manifest's raw entries; whether an area is already done is known only after hashing, and the
	exclusive check runs before any hash), and every partition whose filesystem UUID or label the patch sets. GPT
	fields and the MBR boot code are written through the whole disk, which the write phase locks."""
	devices = {}
	for name, _, _, _, _ in raws:
		if name != 'mbr':
			number = int(name[len('part'):])
			devices[number] = layout['parts'][number]['device']
	for change in changes:
		if change.number is not None and change.field in ('fs_uuid', 'fs_label') and (change.number, change.field) not in skipped_identity:
			devices[change.number] = layout['parts'][change.number]['device']
	return devices

def _reread_partition_table(disk_fd, disk):
	"""Ask the kernel to re-read disk's partition table (BLKRRPART on disk_fd; `partx -u` when the kernel refuses, a
	partition being in use). Quiet: udev settling afterwards shows the outcome."""
	try:
		import fcntl
		fcntl.ioctl(disk_fd, _BLKRRPART)
		return
	except (ImportError, OSError):
		pass
	if check_path('partx'):
		error_count = len(ERRORS)
		try:
			run_command_in_multicmd_with_path_check(['partx', '-u', disk], quiet=True, strict=False)
		finally:
			del ERRORS[error_count:]

@contextlib.contextmanager
def _disk_write_hold(disk, devices, timeout=10):
	"""Hold disk for the write phase; yields {device: descriptor} for devices (None once dropped, see
	_run_identity_commands).

	flock(LOCK_EX) on the whole disk (systemd's block-device locking convention: udev postpones its events for a disk
	locked so, and so does not re-read the partition table mid-phase), retried for up to timeout seconds while udev
	holds its shared lock; then an O_EXCL open of every device, kept to the end, so nothing can mount or claim them
	meanwhile. Raises DiskHoldError when disk cannot be opened or the lock or a hold cannot be taken (what was taken
	is released). On exit the holds are closed first (the kernel cannot re-read a table whose partitions are open
	exclusively), then the partition table is re-read, only when the lock was taken (another tool's lock means the
	table must be left alone), then the lock released (even when the re-read raises).
	"""
	import fcntl
	try:
		disk_fd = os.open(disk, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
	except OSError as e:
		raise DiskHoldError(e.errno, f'cannot open {disk} ({e.strerror})')
	holds = {}
	locked = False
	try:
		deadline = time.time() + timeout
		while True:
			try:
				fcntl.flock(disk_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
				locked = True
				break
			except OSError as e:
				if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN) or time.time() >= deadline:
					raise DiskHoldError(e.errno, f'cannot lock {disk} ({e.strerror})')
				time.sleep(0.1)
		for device in devices:
			try:
				holds[device] = _exclusive_open(device)
			except OSError as e:
				raise DiskHoldError(e.errno, f'{device} could not be held ({e.strerror})')
		yield holds
	finally:
		try:
			for fd in holds.values():
				if fd is not None:
					os.close(fd)
			if locked:
				_reread_partition_table(disk_fd, disk)
		finally:
			# Closing the descriptor releases the lock.
			os.close(disk_fd)

def _run_identity_commands(commands, holds):
	"""Run the identity commands while the write phase holds their partitions. A tool in _TOOLS_NEEDING_EXCLUSIVE
	opens its device exclusively itself: the hold of every held device its command names is dropped for that one
	command and taken again after it. Raises DiskHoldError when a hold cannot be taken again: the remaining commands
	do not run."""
	for command in commands:
		dropped = []
		if command[0] in _TOOLS_NEEDING_EXCLUSIVE:
			for device, fd in list(holds.items()):
				if fd is not None and device in command:
					os.close(fd)
					holds[device] = None
					dropped.append(device)
		if command[0] == _FAT_SERIAL_WRITER:
			_write_fat_serial(*command[1:])
		else:
			run_command_in_multicmd_with_path_check(command, strict=False)
		for device in dropped:
			try:
				holds[device] = _exclusive_open(device)
			except OSError as e:
				raise DiskHoldError(e.errno, f'{device} could not be held again after {command[0]} ({e.strerror})')

def apply_disk_patch(volume_roots, target, mount_points, loop_devices, force=False, max_workers=1, verbose=False, volume_names=None):
	"""Apply a disk patch (layout disk) to target: a GPT block device or disk-image file.

	Everything is checked before anything is written (the filesystem sections are mounted read-write before the raw
	areas are hashed, as before planning): the layout, which partitions are in use, every section's paths, the raw
	areas and the identity values. Every refusal that needs no content hash (in use, read-only live mounts, identity
	changes that cannot be made, the exclusive check, missing raw payloads, sections that cannot be mounted) comes
	before the first raw area is read: a raw area can be gigabytes. Every raw partition with an entry in the patch
	(including one whose area turns out to be already done) and every partition the patch sets a UUID / label on
	must open exclusively (O_EXCL) during planning, or nothing is applied (Disk in use): that also catches
	mounts in another mount namespace. During the raw writes and identity commands the whole disk is flock'ed and
	those partitions held exclusively; a hold that cannot be taken then (or again, after a tool that needs the
	partition to itself) stops the raw areas, boot code and identity changes not yet done, like a failed section.
	Filesystem sections are
	applied first (partition order, ESP last), then raw partition areas, the MBR boot code
	and identity changes; then everything is verified. A section that fails stops the apply
	there: later sections, raw areas, boot code and identity changes are left for a re-run.
	So does a raw area that cannot be written, or that does not hold the new content when read back
	right after its write: later raw areas, the boot code and identity changes.
	After the sections, a write one section skipped as already done that a delete in another took away
	(through a symlinked directory) is restored (see _restore_across_sections), and what one section
	or a restore changed in another section is verified again (see _verify_across_sections); a failure
	there stops the raw areas, boot code and identity changes like a failed section.
	Returns {'sections', 'raw_written', 'raw_skipped', 'identity_changed', 'forced', 'failed'}.
	"""
	meta, sections, volume_roots = _load_patch(volume_roots, volume_names)
	if meta.get('layout') != 'disk':
		raise RuntimeError('Invalid arguments: this is a single-filesystem patch; apply it to a directory or a filesystem image')
	disk_rows = read_disk_tsv(_patch_file(volume_roots[0], meta['disk']))
	_check_disk_entries(meta, disk_rows)
	fs_types = {row.number: row.old for row in disk_rows if row.kind == 'part' and row.field == 'fs_type'}
	target = os.path.abspath(target)
	entries = _mountinfo_entries()
	disk = _attach_disk(target, False, loop_devices)
	pttype = _partition_table_type(disk)
	if not pttype:
		raise RuntimeError(f'Invalid arguments: {_no_partition_table(target)}; a disk patch needs a whole GPT disk (block device or disk image)')
	# fs_params False: nothing in apply reads them, and on EL7 their xfs probe mounts the partition
	layout = read_disk_layout(disk, name=target, pttype=pttype, fs_params=False)
	problems = match_target_layout(disk_rows, layout)
	if problems:
		raise RuntimeError('Disk layout mismatch: ' + '; '.join(problems) + '; nothing applied')
	swaps = _swap_devices()
	in_use = {number: _partition_in_use(part['device'], _device_number(part['device']), entries, swaps)
		for number, part in layout['parts'].items()}
	changes, refusals, warnings = _plan_identity(disk_rows, layout, in_use)
	# Every refusal that needs no content hash comes before the first one: a raw area can be gigabytes.
	raw_refusals = []
	for name, _, _, _, _ in meta['raws']:
		number = None if name == 'mbr' else int(name[len('part'):])
		if number is not None and in_use.get(number):
			# Refused without reading it: a live area (an LVM PV, say) can be hundreds of GB. So whether it
			# already holds the new content (a live re-run) is not known either.
			raw_refusals.append(f'partition {number} is {in_use[number]}; this patch carries its raw area, '
				'which cannot be checked or written while it is in use')
	for name, _, _ in sections:
		part = layout['parts'][int(name[len('part'):])]
		live, live_read_only = _live_mount(_device_number(part['device']), entries, part['device'])
		if live and live_read_only:
			refusals.append(f'partition {name[len("part"):]} is mounted read-only at {live}')
	if raw_refusals:
		done = 'it if it is' if len(raw_refusals) == 1 else 'each one that is'
		raise RuntimeError('Disk in use: ' + '; '.join(refusals + raw_refusals)
			+ f'; apply the patch offline (an offline apply skips {done} already done)')
	if refusals:
		raise RuntimeError('Disk in use: ' + '; '.join(refusals) + '; apply this patch offline')
	commands, unsupported = _identity_command_list(changes, layout, disk)
	if unsupported and not force:
		raise RuntimeError('Identity change error: ' + '; '.join(text for _, _, text in unsupported) + '; nothing applied (use -fa to apply the rest)')
	for _, _, text in unsupported:
		print(f'Warning: {text}; skipped', file=sys.stderr)
	for text in warnings:
		print(f'Warning: {text}', file=sys.stderr)
	skipped_identity = {(number, field) for number, fields, _ in unsupported for field in fields}
	# The kernel answers for every mount namespace and for hidden mounts, which _partition_in_use cannot see.
	write_devices = _write_phase_devices(meta['raws'], changes, layout, skipped_identity)
	exclusive = _exclusive_refusals(write_devices)
	if exclusive:
		raise RuntimeError('Disk in use: ' + '; '.join(exclusive) + '; nothing applied')
	for _, raw_file, _, _, size in meta['raws']:
		if not _raw_payload_present(volume_roots, raw_file, size):
			raise RuntimeError(f'Incomplete patch: raw payload {raw_file} is missing or damaged; nothing applied')
	with _patch_hash_settings(meta) as (compare_hash, full_hash):
		roots = {}
		for name, _, _ in sections:
			part = layout['parts'][int(name[len('part'):])]
			root = _mount_partition(part['device'], False, mount_points)
			if root is None:
				raise RuntimeError(f"Disk layout mismatch: partition {name[len('part'):]} ({part['fs_type']}) cannot be mounted read-write; nothing applied")
			roots[name] = root
		# Only now the raw areas are read: every refusal that needs no hash has run.
		raw_plan = []
		for name, raw_file, old_sha, new_sha, size in meta['raws']:
			number = None if name == 'mbr' else int(name[len('part'):])
			device = disk if number is None else layout['parts'][number]['device']
			found = _hash_area(device, 0, size)
			action = _plan_raw(old_sha, new_sha, found)
			payload = None
			if action != 'skip':
				payload = _raw_payload(volume_roots, raw_file, new_sha, size)
				if payload is None:
					raise RuntimeError(f'Incomplete patch: raw payload {raw_file} is missing or damaged; nothing applied')
			raw_plan.append({'name': name, 'device': device, 'size': size, 'payload': payload, 'action': action,
				'found': found, 'new': new_sha})
		plans = []
		for name, payload_dir, rows in sections:
			part = layout['parts'][int(name[len('part'):])]
			fs_type = fs_types.get(name[len('part'):], '')
			plans.append(_plan_section(name, rows, _section_volume_roots(volume_roots, payload_dir), roots[name], compare_hash, full_hash, max_workers,
				_has_posix_metadata(fs_type), _has_case_insensitive_names(fs_type, part['device']), tz_tolerant=_is_fat(fs_type)))
		raw_conflicts = [entry for entry in raw_plan if entry['action'] == 'conflict']
		extra = [(f"raw {entry['name']}: content matches neither the patch base nor the new state (found {entry['found'][:12]})",
			f"raw {entry['name']}: content differs") for entry in raw_conflicts]
		for plan in plans:
			_preflight_section(plan)
		_resolve_section_conflicts(plans, force, extra)
		summaries = {}
		ran = []
		stopped = None
		order = sorted(plans, key=lambda plan: (layout['parts'][int(plan.name[len('part'):])]['type_guid'].upper() == _ESP_TYPE_GUID,
			int(plan.name[len('part'):])))
		for plan in order:
			# A failed section (ENOSPC on the root, say) stops everything after it: the ESP, raw areas,
			# boot code and identity changes could otherwise leave the node unbootable.
			if stopped is None:
				outcome = {}
				summaries[plan.name] = _apply_section(plan, max_workers, verbose, full_hash, compare_hash, outcome)
				ran.append((plan, summaries[plan.name], outcome))
				if summaries[plan.name]['failed']:
					stopped = plan.name
		# While every section is still mounted, before any raw area is written. A restore or a final verify that
		# fails stops the raw areas, boot code and identity changes like a failed section.
		_restore_across_sections(ran, max_workers, verbose, full_hash, compare_hash)
		_verify_across_sections(ran, max_workers, full_hash, compare_hash)
		if stopped is None:
			stopped = next((plan.name for plan, summary, _ in ran if summary['failed']), None)
		# Last mount first (see clean_up): order is the order they were applied in, plans the order they were mounted in.
		for plan in reversed(plans):
			# A target that is live (mounted by someone else) is only bound here, and taking the bind off writes nothing; one hpcp
			# mounted itself is written by its unmount.
			_syncfs(plan.target_root)
			_release_mount(plan.target_root, mount_points)
	failed = sum(summary['failed'] for summary in summaries.values())
	pending = [entry for entry in raw_plan if entry['action'] != 'skip'] if stopped is None else []
	attempted = []
	raw_stopped = None
	hold_error = None
	if stopped is None and (pending or commands):
		try:
			# The disk is locked (udev leaves it alone) and every partition written here is held exclusively
			# (nothing can mount it) from the first raw write to the last identity command.
			with _disk_write_hold(disk, sorted(write_devices.values())) as holds:
				# Partition areas first, the MBR boot code last. A write that fails stops the rest and the identity
				# changes: boot code pointing at a core image that is not there would leave the node unbootable.
				# So does one that raised no error but does not hold the new content when read back past the page cache.
				for entry in sorted(pending, key=lambda entry: entry['name'] == 'mbr'):
					attempted.append(entry)
					try:
						_write_area(entry['device'], entry['payload'], 0, entry['size'])
						if _hash_area(entry['device'], 0, entry['size'], direct=True) != entry['new']:
							entry['error'] = 'does not hold the new content after writing'
					except OSError as e:
						entry['error'] = str(e)
					if entry.get('error'):
						raw_stopped = entry['name']
						break
				if raw_stopped is None:
					_run_identity_commands(commands, holds)
		except DiskHoldError as e:
			hold_error = e.strerror
			failed += 1
			# Raw areas and earlier identity commands may be done already; a re-run skips them.
			eprint(f'Disk in use: {hold_error}; the write phase stopped there: the raw areas, boot code and identity changes '
				'not yet done were not applied; fix the cause and re-run')
	if stopped is None:
		# The holds are released and the partition table re-read: wait until udev shows every partition again.
		_settle_partitions(disk, sorted(layout['parts']))
	# Verify after the identity commands: sgdisk rewriting the GPT must not have undone a raw write.
	written = 0
	for entry in attempted:
		reason = entry.get('error')
		if not reason:
			try:
				if _hash_area(entry['device'], 0, entry['size'], direct=True) == entry['new']:
					written += 1
					continue
				reason = 'does not hold the new content after writing'
			except OSError as e:
				reason = str(e)
		failed += 1
		eprint(f"Raw area error: {entry['name']}: {reason}")
	changed = 0
	applied = ([change for change in changes if (change.number, change.field) not in skipped_identity]
		if stopped is None and raw_stopped is None and hold_error is None else [])
	if applied:
		after = read_disk_layout(disk, pttype=pttype, fs_params=False)
		for change in applied:
			current = str(after['disk'].get('guid', '')) if change.number is None else str(after['parts'][change.number][change.field])
			if current == change.new:
				changed += 1
			else:
				failed += 1
				where = 'disk' if change.number is None else f'partition {change.number}'
				eprint(f'Identity change error: {where} {change.field} is {current!r}, expected {change.new!r}')
	for name in sorted(summaries, key=lambda name: int(name[len('part'):])):
		item = summaries[name]
		print(f"Section {name}: deleted {item['deleted']}, added {item['added']}, modified {item['modified']}, "
			f"skipped {item['skipped']}, restored {item.get('restored', 0)}, forced {item['forced']}, failed {item['failed']}")
	summary = {
		'sections': summaries,
		'raw_written': written,
		'raw_skipped': sum(1 for entry in raw_plan if entry['action'] == 'skip'),
		'identity_changed': changed,
		'forced': sum(summary['forced'] for summary in summaries.values()) + sum(1 for entry in attempted if entry['action'] == 'conflict'),
		'failed': failed,
	}
	print(f"Disk patch summary: {len(summaries)} section(s), added {sum(item['added'] for item in summaries.values())}, "
		f"modified {sum(item['modified'] for item in summaries.values())}, deleted {sum(item['deleted'] for item in summaries.values())}, raw written {written}, raw skipped {summary['raw_skipped']}, "
		f"identity changed {changed}, forced {summary['forced']}, failed {failed}")
	if stopped is not None:
		# Same category as the section's own failures (_verify_rows); a re-run skips what is done.
		later = 'later sections, raw areas' if len(summaries) < len(plans) else 'raw areas'
		eprint(f'Patch verify error: stopping: section {stopped} failed; {later}, boot code and identity changes '
			f'were not applied; fix the cause and re-run')
	elif raw_stopped is not None:
		later = 'the identity changes were' if raw_stopped == 'mbr' else 'later raw areas, the boot code and identity changes were'
		eprint(f'Raw area error: stopping: raw area {raw_stopped} could not be written; {later} not applied; fix the cause and re-run')
	return summary

#%% ---- Remove Extra ----
def _in_root_lost_and_found(path, dest_root):
	"""True for a filesystem's own lost+found (directly at a mount point) below dest_root, or anything in it: fsck's
	recovered orphans, never extra."""
	path, dest_root = os.path.abspath(path), os.path.abspath(dest_root)
	while path != dest_root and path.startswith(dest_root.rstrip(os.sep) + os.sep):
		if os.path.basename(path) == 'lost+found' and os.path.ismount(os.path.dirname(path)):
			return True
		path = os.path.dirname(path)
	return False

def _covered_directories(src_paths, dests, dest_image=False, exclude=None, max_workers=56, parallel_file_listing=True):
	"""The destination directories a copy of src_paths into dests covers, as absolute paths, judged as -rme judges a file (by
	where the copy put it, _landings): where each directory of a directory source landed (from the source's listing, which a
	run's copy has cached), and each source's landing with every directory on the way to it (-di's parents, a list's)."""
	mapping = _src_to_dest_map(src_paths, dests, dest_image)
	by_source = _by_source(mapping)
	covered = set()
	for _, actual_dests in mapping:
		for actual_dest in actual_dests:
			covered.update(_path_and_parents(actual_dest))
	for src in src_paths:
		if not src or os.path.islink(src) or not os.path.isdir(src) or (exclude and is_excluded(_listed_root(os.path.abspath(src)), exclude)):
			continue
		# Spelled as the copy's job lists it (_copy_job: absolute, 'path/'), so a run's cached listing answers: no second walk.
		folders = get_file_list(os.path.abspath(src) + os.sep, max_workers=max_workers, exclude=exclude, parallel_file_listing=parallel_file_listing)[3]
		for folder in folders:
			covered.update(_landings(os.path.abspath(folder), by_source))
	return covered

def _without_excluded_destinations(dests, exclude):
	"""The destinations that -rme cleans: dests without those that exclude itself fits, as it is written (/backup/ or /back* for
	-d /backup/): all that is there stays, and a note says so. /backup, which only keeps the copy out of itself, or a folder that a
	destination lies in, leaves it to be cleaned: who mirrors into it wants the extras gone."""
	cleaned = []
	for dest in dests:
		if is_excluded(dest, exclude):
			_line(f'Destination path excluded: {dest} is excluded: -rme removes nothing there\n', sys.stdout, note=True)
		else:
			cleaned.append(dest)
	return cleaned

def remove_extra_dirs(src_paths, dests,exclude=None,dest_image=False,keep=(),dest_roots=None,named=None,covered=None):
	"""
	Removes extra directories in destination that are not present in the source paths.

	A destination directory is the copy's when the copy covers it (covered: _covered_directories, which hpcp() takes from
	the copy's listings before -rme's file removal clears them; else listed here): where a directory of a directory source
	landed, or on the way to a source's landing. One under another spelling (case, normal form) is the copy's too, where
	the destination reads both as one name. Judged only below where a directory source lands (all of a -di image).
	Excluded directories, mount points and a filesystem's own lost+found, with everything below them, are left alone,
	and so are symlinks and the link targets create_sym_links tracked (keep, see _kept_paths); a directory that still
	holds entries (excluded files, say) is kept.

	:param src_paths: list of source paths
	:param dest: destination path
	:return: None
	"""
	# Skip if the dest path is too long
	newDests = []
	for d in dests:
		if len(d) > 4096:
			eprint(f'Destination path length error: {d} is too long')
		else:
			newDests.append(d)
	too_long = any(len(d) > 4096 for d in dests)
	dests = newDests
	if not dests:
		if too_long:
			eprint(f'All destination paths are too long: Skipping {src_paths}')
		return 0, 0, set(), frozenset()
	mapping = _src_to_dest_map(src_paths, dests, dest_image)
	if covered is None:
		covered = _covered_directories(src_paths, dests, dest_image, exclude)
	# Only below where a directory source lands (a list's directories, as remove_extra_files); -di is judged whole.
	scope = None if dest_image else {actual_dest for _, actual_dests in _directory_sources(mapping) for actual_dest in actual_dests}
	guarded = _source_guard(src_paths if named is None else named)
	kept = _kept_paths(keep, mapping)
	copied_roots = {actual_dest for _, actual_dests in mapping for actual_dest in actual_dests}
	excluded_roots = _excluded_roots(mapping, exclude)
	# {extra directory: (the destination root it lies below, its name as the walk spells it)}; each destination's
	# identity before the walk (pinned before the copy when hpcp() runs it, see remove_extra_files): one that now leads
	# elsewhere is not cleaned.
	extraDirs = {}
	if dest_roots is None:
		dest_roots = _destination_roots(dests)
	dests = [dest for dest in dests if os.path.abspath(dest) in dest_roots]
	visible_mounts = _visible_mount_points()
	print(pformat(dests))
	for dest in dests:
		# Another filesystem below it (a mount or bind mount, another device), as remove_extra_files' listing.
		boundary = _filesystem_boundary(dest, dest_roots[os.path.abspath(dest)][0], visible_mounts)
		dest_root = os.path.abspath(dest)
		dest_prefix = dest_root.rstrip(os.sep) + os.sep
		words = _in_words_of(dest, exclude)
		def keep_holding(path):
			# Another filesystem is in it: it, and the directories holding it, are not extra (up to the destination,
			# '/' too: dirname('/') is '/').
			path = os.path.abspath(path)
			while path != dest_root and path.startswith(dest_prefix):
				extraDirs.pop(path, None)
				path = os.path.dirname(path)
		def entered_elsewhere(path):
			# A filesystem mounted on entering it (an NFSv4 submount, an automount): not walked, and not extra.
			print(f"Skipping mount point: {path}")
			keep_holding(path)
		for dirpath, dirnames, _ in _walk(dest, device=boundary[1], foreign=entered_elsewhere):
			walk_into = []
			for dirname in dirnames:
				# No trailing separator: excludes match a directory as the listing does ('*/cache').
				dest_dir_path = os.path.join(dirpath, dirname)
				# The walk already pruned excluded parents: only the directory's own source path is left to check.
				if exclude and (is_excluded(dest_dir_path, words, True)
						or _excluded_at_source(os.path.abspath(dest_dir_path), mapping, exclude, parents_checked=True, excluded_roots=excluded_roots)):
					print(f"Skipping excluded directory: {dest_dir_path}")
					continue
				# A mount point first, by name (an lstat of it would reach the mounted filesystem: a dead NFS server hangs).
				if dest_dir_path in boundary[0]:
					print(f"Skipping mount point: {dest_dir_path}")
					keep_holding(dest_dir_path)
					continue
				# Another filesystem by device: the walk checks it as it enters it (entered_elsewhere). A symlink is
				# among the walk's filenames then (its d_type); without a device boundary (Windows), among dirnames.
				if boundary[1] is None and os.path.islink(dest_dir_path):
					continue
				if dirname == 'lost+found' and os.path.ismount(dirpath):
					# The filesystem's own (fsck's recovered orphans go there): not part of any copy.
					print(f"Skipping lost+found: {dest_dir_path}")
					continue
				walk_into.append(dirname)
				path = os.path.abspath(dest_dir_path)
				if (path not in covered and not _is_kept(path, kept, os.path.abspath(dest), copied_roots)
						and (scope is None or any(part in scope for part in _path_and_parents(path)))):
					extraDirs[path] = (os.path.abspath(dest), dest_dir_path)
			# Excluded trees and other filesystems are never walked into.
			dirnames[:] = walk_into
	# A destination may read two spellings of a name (case, normal form) as one: a covered directory is then listed under the
	# spelling that was there first. Asked of the destination (_RealPlaces: one probe a directory, for all its spellings); one
	# that cannot be asked keeps it.
	if extraDirs:
		folds = {_folded(path): [] for path in extraDirs}
		roots = tuple(os.path.abspath(dest).rstrip(os.sep) + os.sep for dest in dests)
		for path in covered:
			if path.startswith(roots):
				kin = folds.get(_folded(path))
				if kin is not None:
					kin.append(path)
		pairs = [(path, other) for path in extraDirs for other in folds[_folded(path)] if other != path]
		if pairs:
			places = _RealPlaces()
			places.expect(itertools.chain.from_iterable(pairs))
			for path in {path for path, other in pairs if places.same_place(path, other) is not False}:
				del extraDirs[path]
	for path, (_, name) in list(extraDirs.items()):
		if guarded(name, 'dir'):
			print(f"Not removing {name}: it is a source or lies in one")
			del extraDirs[path]
	# Once the walks have entered them all (one on another device then is no longer here).
	for _, name in extraDirs.values():
		print(f"Deleting extra directory: {_printable_path(name)}")
	# Deepest first, by descriptors from each pinned destination root without following symlinks (_remove_listed_files), with
	# the removal's line.
	ordered = sorted(extraDirs, key=lambda path: (-len(pathlib.Path(path).parts), path))
	_remove_listed_files(_items_below(((directory, extraDirs[directory][0]) for directory in ordered), dest_roots, sort=False), rmdir=True,
		one_filesystem=True, progress=_RemoveProgress())
	_end_line()

def _source_guard(src_paths):
	"""-rme's last word on a path it found extra: guarded(path, kind) is True when path (as the destination's walk spells
	it; kind 'dir', 'file' or 'link') is a source or lies in one, whatever the destination calls it: a source named
	inside the destination (hpcp out/sub/ b/ -d out/, a list entry inside it), a named link. Asked by identity,
	(st_dev, st_ino). The walks never follow a link, so each directory they found is what its name says: one stat of each
	(once) answers for everything below it, and a file or a link is stat'ed only in a directory that holds a file source. A link is
	judged as a link, never by where it leads: one that leads into a source is an extra like any other (a move that would
	land a file on its source is refused before any copy). (A directory that holds a source holds something, so it is
	never removed.) src_paths: the sources as named, those the copy left in place too."""
	def identity(path):
		try:
			st = os.stat(path)
			return st.st_dev, st.st_ino
		except OSError:
			return None
	dirs, files, file_parents, parents_seen = set(), set(), set(), {}
	for src in src_paths or ():
		try:
			st = os.lstat(src)
		except OSError:
			continue
		if stat.S_ISDIR(st.st_mode):
			dirs.add((st.st_dev, st.st_ino))
			continue
		# A file, or a link (copied as one): it, and what a link leads to; and the directories they are in (each once).
		files.add((st.st_dev, st.st_ino))
		places = [os.path.dirname(os.path.abspath(src))]
		target = identity(src) if stat.S_ISLNK(st.st_mode) else None
		if target:
			(dirs if os.path.isdir(src) else files).add(target)
			places.append(os.path.dirname(os.path.realpath(src)))
		for place in places:
			if place not in parents_seen:
				parents_seen[place] = identity(place)
				file_parents.add(parents_seen[place])
	file_parents.discard(None)
	# {directory: (it is or lies in a source, its identity)}, each asked once.
	known = {}
	def directory(path):
		# Up the directories to the first one answered, then each answered on the way down. (Above a destination only a
		# source that holds it can answer yes, and hpcp() then runs no -rme.)
		chain = []
		while path not in known:
			chain.append(path)
			parent = os.path.dirname(path)
			if parent == path:
				break
			path = parent
		answer = known[path][0] if path in known else False
		for part in reversed(chain):
			found = identity(part)
			answer = answer or found in dirs
			known[part] = answer, found
		return known[chain[0] if chain else path]
	def guarded(path, kind='file'):
		if not (dirs or files):
			return False
		path = os.path.abspath(path)
		if kind == 'dir':
			return directory(path)[0]
		inside, parent = directory(os.path.dirname(path))
		if inside:
			return True
		if parent not in file_parents:
			# No file or link source is in this directory: asked once a directory, not once an extra (an lstat each on NFS).
			return False
		if kind != 'link':
			return identity(path) in files
		# A link is itself a source only when it is a named one (copied as a link): where it leads does not make it one.
		# A named link, dangling too, put its own directory in file_parents.
		try:
			st = os.lstat(path)
		except OSError:
			return False
		return (st.st_dev, st.st_ino) in files
	return guarded

def _directory_sources(mapping):
	"""The directory sources of _src_to_dest_map's mapping: what -rme cleans below when a source came from a list."""
	return [(src_abs, actual_dests) for src_abs, actual_dests in mapping if os.path.isdir(src_abs) and not os.path.islink(src_abs)]

class _TakesContents(str):
	"""A destination that takes what the run's one directory source holds, though neither was given a slash (hpcp src -d out): each -d
	of several says so for itself (get_dest_from_path), and _source_dest reads it."""
	__slots__ = ()

def _source_dest(src, dest, dest_image=False):
	"""Where source src lands for destination dest, as an absolute path: the one rule the copy and -rme share.
	See _src_to_dest_map for the layouts; a source from a list lands at dest/<its landing> (_ListedSource)."""
	if dest_image:
		return os.path.abspath(dest + os.path.abspath(src))
	if isinstance(src, _ListedSource):
		return os.path.abspath(os.path.join(dest, src.landing))
	# basename respects trailing separators: 'src/' -> '', 'src' -> 'src'. '.' and '..' give no name to land under either:
	# their contents land in the destination, and a landing never leaves it.
	sourceFolderName = os.path.basename(src)
	if os.path.basename(dest) == '' and not isinstance(dest, _TakesContents) and sourceFolderName not in ('', os.curdir, os.pardir):
		return os.path.abspath(os.path.join(dest, sourceFolderName))
	return os.path.abspath(dest)

def _src_to_dest_map(src_paths, dests, dest_image=False):
	"""Build ``[(src_abs, [actual_dest_abs, ...]), ...]`` mirroring process_copy.

	``process_copy`` decides per-src whether each ``dest`` gains the src
	basename or receives the src contents directly:
	  * ``hpcp src dest/``   -> files land in ``dest/src/...``
	  * ``hpcp src/ dest/``  -> files land in ``dest/...``
	  * ``hpcp src dest``    -> ``get_dest_from_path`` first appends ``/`` to
	                            both, so it behaves like ``hpcp src/ dest/``
	  * with ``dest_image`` (``-di``) -> files land in ``dest/<absolute src>/...``
	                            for every dest, trailing separator or not
	  * a source from a list -> files land in ``dest/<its path>`` (``_ListedSource``)

	The list is sorted by ``src_abs`` length (longest first) so that nested
	srcs are attributed to the most specific entry.
	"""
	mapping = []
	for src in src_paths or []:
		if not src:
			continue
		mapping.append((os.path.abspath(src), [_source_dest(src, dest, dest_image) for dest in dests]))
	mapping.sort(key=lambda item: len(item[0]), reverse=True)
	return mapping

def _listed_root(src_abs):
	"""A source root as the copy names it: 'path/' for a directory, as is for a file or a symlink (recreated as a link)."""
	return src_abs.rstrip(os.sep) + os.sep if os.path.isdir(src_abs) and not os.path.islink(src_abs) else src_abs

def _excluded_roots(mapping, exclude):
	"""The source roots (from _src_to_dest_map's mapping) that exclude leaves out whole, as the copy names them."""
	return {src_abs for src_abs, _ in mapping if exclude and is_excluded(_listed_root(src_abs), exclude)}

def _excluded_at_source(dest_path, mapping, exclude, parents_checked=False, excluded_roots=None):
	"""True when dest_path is the copy of a source path that exclude leaves out: that path, or a directory above it
	below its source root (parents_checked: the caller already pruned those), or the source root itself as the copy
	names it (_listed_root: '*/cache/' matches a directory root, '*/cache' does not). -e names source paths here: a pattern that
	names one of the destination is its caller's. mapping: _src_to_dest_map's result; excluded_roots:
	_excluded_roots' result, when the caller has it. When several sources share a destination and one is excluded,
	any path there may be its copy, and is kept."""
	if not exclude:
		return False
	if excluded_roots is None:
		excluded_roots = _excluded_roots(mapping, exclude)
	for src_abs, actual_dests in mapping:
		for actual_dest in actual_dests:
			if dest_path != actual_dest and not dest_path.startswith(actual_dest.rstrip(os.sep) + os.sep):
				continue
			if src_abs in excluded_roots:
				return True
			source = os.path.normpath(os.path.join(src_abs, os.path.relpath(dest_path, actual_dest)))
			parts = (source,) if parents_checked else _path_and_parents(source, stop=src_abs)
			if source != src_abs and any(is_excluded(part, exclude, parents_checked or part != source) for part in parts):
				return True
	return False

def _kept_paths(keep, mapping):
	"""The link targets -rme keeps, from create_sym_links' (target, target's source, link) triples. Left out: a target
	that holds its own link (a link to '..' would keep everything), and one inside a copied tree that is that tree's copy
	of the same source path (judged like any other). One that came from another source is kept."""
	kept = set()
	for dest_target, source_target, link_path in keep:
		dest_target = os.path.abspath(dest_target)
		if link_path == dest_target or link_path.startswith(dest_target.rstrip(os.sep) + os.sep):
			continue
		covered = False
		for src_abs, actual_dests in mapping:
			for actual_dest in actual_dests:
				if dest_target == actual_dest or dest_target.startswith(actual_dest.rstrip(os.sep) + os.sep):
					mapped = os.path.normpath(os.path.join(src_abs, os.path.relpath(dest_target, actual_dest)))
					covered = covered or mapped == os.path.normpath(os.path.abspath(source_target))
		if not covered:
			kept.add(dest_target)
	return kept

def _is_kept(path, kept, root, copied_roots=frozenset()):
	"""True when the nearest of path and the directories above it (below root) that is a kept path (_kept_paths) or a
	copied tree's root is a kept path: a copied tree inside a kept directory is still judged as that tree's copy."""
	for part in _path_and_parents(path, stop=root.rstrip(os.sep) or os.sep):
		if part in kept:
			return True
		if part in copied_roots:
			return False
	return False

def _expected_dest_paths(src_entries, src_paths, dests, dest_image=False, mapping=None):
	"""Compute the set of absolute dest paths each src entry should occupy (dest_image: see _src_to_dest_map;
	mapping: its result, when the caller has it)."""
	expected = set()
	if not src_entries:
		return expected
	if mapping is None:
		mapping = _src_to_dest_map(src_paths, dests, dest_image)
	by_source = _by_source(mapping)
	for entry in src_entries:
		if entry and os.path.isabs(entry):
			expected.update(_landings(os.path.abspath(entry), by_source))
	return expected

def _by_source(mapping):
	"""{source: its landing in each destination}, from _src_to_dest_map's mapping, for _landings."""
	by_source = {}
	for src_abs, actual_dests in mapping:
		by_source.setdefault(src_abs, []).extend(actual_dests)
	return by_source

def _landings(entry_abs, by_source):
	"""Where the copy put entry_abs, a path of a source (by_source: _by_source): one place in each destination for each source
	it lies in or is. By the entry's ancestors, not each entry against each source: a list gives one source per file. Every
	source above an entry counts: each copied it to its own place."""
	for src_abs in _path_and_parents(entry_abs):
		actual_dests = by_source.get(src_abs)
		if actual_dests is None:
			continue
		if src_abs == entry_abs:
			yield from actual_dests
		else:
			rel = os.path.relpath(entry_abs, src_abs)
			yield from (os.path.join(actual_dest, rel) for actual_dest in actual_dests)

def remove_extra_files(total_file_list, dests,max_workers,verbose,files_per_job,single_thread=False,exclude=None,parallel_file_listing=False,src_paths=None,sym_links=None,dest_image=False,keep=(),dest_roots=None,listed=None,named=None,remove_force=False):
		"""Remove files in ``dests`` that have no counterpart in ``total_file_list``. ``remove_force`` (-rf): no prompt.

		``total_file_list`` may contain absolute src-side paths (as returned by
		``process_copy``) or already-trimmed relative paths (as loaded from a
		stored file list). When ``src_paths`` is provided, we compute the
		expected absolute dest path for each src entry by mirroring how
		``process_copy`` maps src into dest, then subtract from the actual
		dest listing. When ``src_paths`` is omitted, the legacy trim-based
		comparison is used (callers must then pass already-trimmed entries).
		``sym_links`` is the ``{src_link: [dest_links]}`` mapping returned by
		``process_copy``; its keys are added to the src side so legitimately
		copied symlinks are not mistaken for extras. ``dest_image``: the copy used
		the ``-di`` layout (see ``_src_to_dest_map``). ``keep``: destination paths
		(and everything below them) that are never extra: the link targets
		create_sym_links tracked (see _kept_paths). ``dest_roots``: the
		destinations as _checked_destination_roots gave them (pinned before
		the copy); a destination left out of it is not cleaned.
		"""
		print(f"Removing extra files from {dests} with {max_workers} workers")
		# Each destination's identity, before it is listed (pinned before the copy when hpcp() runs it): the removal,
		# after the prompt, goes from it by descriptors. A destination that now leads elsewhere is not cleaned.
		if dest_roots is None:
			dest_roots = _destination_roots(dests)
		dests = [dest for dest in dests if os.path.abspath(dest) in dest_roots]
		visible_mounts = _visible_mount_points()
		# {extra path: the destination root it was listed below}
		extra_roots = {}
		src_entries = set(total_file_list) if total_file_list else set()
		if sym_links:
			src_entries.update(sym_links.keys() if hasattr(sym_links, 'keys') else sym_links)
		inDestNotInSrc = set()
		unknown_lists = 0
		if src_paths:
			mapping = _src_to_dest_map(src_paths, dests, dest_image)
			expected = _expected_dest_paths(src_entries, src_paths, dests, dest_image, mapping)
			# Only what a directory source's copy covers is judged: a source says what to copy, not that the rest of the
			# destination is extra (9.81 moved list sources; 9.83 and earlier judged all of out/ for hpcp b -d out/, deleting
			# out/keep). src/ lands in the destination itself, which is all judged. -di mirrors each source at its absolute
			# path in the image, which is judged whole.
			listed_scope = None
			if _has_listed(src_paths) if listed is None else listed:
				mapping = _directory_sources(mapping)
				listed_scope = {actual_dest for _, actual_dests in mapping for actual_dest in actual_dests}
				print("Sources from a list: only the directories it names are cleaned of extra files")
			elif not dest_image:
				listed_scope = {actual_dest for _, actual_dests in _directory_sources(mapping) for actual_dest in actual_dests}
			guarded = _source_guard(src_paths if named is None else named)
			kept = _kept_paths(keep, mapping)
			copied_roots = {actual_dest for _, actual_dests in mapping for actual_dest in actual_dests}
			excluded_roots = _excluded_roots(mapping, exclude)
			for dest in dests:
				dest_abs_root = os.path.abspath(dest)
				# A filesystem mounted below the destination is left alone, as rsync -x: not even listed.
				dest_file_list, links, _, _ = get_file_list(dest, max_workers=max_workers, exclude=_in_words_of(dest, exclude), parallel_file_listing=parallel_file_listing,
					boundary=_filesystem_boundary(dest, dest_roots[dest_abs_root][0], visible_mounts))
				actual = {os.path.abspath(p) for p in dest_file_list}
				link_paths = {os.path.abspath(p) for p in links}
				actual.update(link_paths)
				# Only consider entries that actually live under this dest so we
				# never accidentally point os.remove outside of the destination.
				extra = actual - expected
				# A destination may answer to a name in another spelling (case, normal form): what the copy wrote is then
				# listed under the name that was there first. An expected name the listing lacks that is there all the same is that
				# file under another spelling (not by its number: exFAT through FUSE gives each spelling a number of its own).
				written = {_folded(path) for path in expected - actual if path.startswith(dest_abs_root + os.path.sep) and os.path.lexists(path)} if extra else ()
				for path in extra:
					if written and _folded(path) in written:
						continue
					if path == dest_abs_root or path.startswith(dest_abs_root + os.path.sep):
						if listed_scope is not None and not any(part in listed_scope for part in _path_and_parents(path)):
							continue
						# The copy of an excluded source path is not extra: it was left out, not deleted.
						if (not _excluded_at_source(path, mapping, exclude, excluded_roots=excluded_roots) and not _is_kept(path, kept, dest_abs_root, copied_roots)
								and not _in_root_lost_and_found(path, dest_abs_root)):
							if guarded(path, 'link' if path in link_paths else 'file'):
								print(f"Not removing {path}: it is a source or lies in one")
								continue
							inDestNotInSrc.add(path)
							extra_roots[path] = dest_abs_root
		else:
			for dest in dests:
				listed_root = os.path.abspath(dest)
				dest_file_list,links,_ ,_ = get_file_list(dest, max_workers=max_workers,exclude=_in_words_of(dest, exclude),parallel_file_listing=parallel_file_listing,
					boundary=_filesystem_boundary(dest, dest_roots[listed_root][0], visible_mounts))
				dest_trimmed = trim_paths(dest_file_list,dest)
				dest_trimmed.update(trim_paths(links,dest))
				# trim_paths roots everything at os.path.dirname(dest); rebuild
				# absolute paths against the same base or we'd double up the
				# dest basename when ``dest`` lacks a trailing separator.
				# A bare name ('data', '.') has no directory part: its extras are relative to the CWD (not to /).
				dest_base = os.path.dirname(dest) or os.curdir
				not_comparable = 0
				if dest_trimmed and not (dest_trimmed & src_entries):
					# As a missing list: nothing is known of what belongs here.
					eprint(f"Remove skipped: the stored list matches nothing in {dest}: not removing extra files from it")
					unknown_lists += 1
					continue
				for file in dest_trimmed - src_entries:
					if '\n' in file:
						# A line break in a stored list separates entries: the list cannot say whether this name is in it.
						not_comparable += 1
						continue
					path = os.path.join(dest_base, file)
					inDestNotInSrc.add(path)
					extra_roots[path] = dest
				if not_comparable:
					print(f"{not_comparable} name(s) with a line break cannot be told from the stored list's lines: not treated as extra")
		print('-'*80)
		print("Files in dest but not in src:")
		for file in inDestNotInSrc:
			print(_printable_path(file))
		print('-'*80)
		if len(inDestNotInSrc) == 0:
			if not unknown_lists:
				print(f"No extra files found in {dests}")
		else:
			print(f"Files in dest but not in src count: {len(inDestNotInSrc)}")
			if not remove_force:
				_confirm("Do you want to delete them? (y/n)", "Not deleting extra files")
			start_time = time.monotonic()
			# By descriptors from each pinned destination root, without following symlinks (_remove_listed_files): a
			# destination directory swapped for a symlink while the prompt waited is not removed through. Serially with
			# the removal's line (the pool's jobs show the "Deleted" bar).
			_remove_items(_items_below(((path, extra_roots[path]) for path in inDestNotInSrc), dest_roots), single_thread, max_workers,
				verbose, files_per_job, one_filesystem=True, progress=_RemoveProgress())
			_end_line()
			# The destinations' listings (cached) still show what was removed.
			_get_file_list_cache.clear()
			endTime = time.monotonic()
			print(f"Time taken to remove extra files: {endTime-start_time:0.4f} seconds")

#%% ---- Main Helper Functions ----
def mount_src_image(src_images: list,src_paths: list,mount_points: list,loop_devices: list,left_out: list = None):
	"""Mount every partition of src_images read-only, its mount point added to src_paths; returns the images' names, joined.
	left_out (a list) is given each image that is not there and each filesystem that cannot be mounted: a source the copy does
	without, as one that is not there (hpcp())."""
	left_out = [] if left_out is None else left_out
	def skip(partition, when=''):
		print(f"Partition {partition} cannot be mounted{when}, skipping")
		if _probe_fs_type(partition, '-u', 'filesystem'):
			left_out.append(partition)
	src_str = ''
	for src in src_images:
		if not os.path.exists(src):
			eprint(f"Source image not found: {src} does not exist{_expand_hint(src)}")
			left_out.append(src)
			continue
		src_str += f"{os.path.basename(src)}-"
		# we will mount the all image all partitions to seperate temorary folders and add them to src_paths
		loop_device_dest = create_loop_device(src,read_only=True)
		loop_devices.append(loop_device_dest)
		partitions = get_partitions(loop_device_dest)
		if not partitions:
			# if there are no partitions, we mount the image directly
			partitions = [loop_device_dest]
		for partition in partitions:
			try:
				target_mount_point = _mount_directory(mount_points)
				print(f"Mounting {partition} at {target_mount_point}")
				# read-only, an xfs with nouuid: an image of a filesystem that is mounted here has its UUID
				run_command_in_multicmd_with_path_check(_dd_source_mount_command(partition, target_mount_point),strict=False)
				# verify mount 
				if os.path.ismount(target_mount_point):
					src_paths.append(target_mount_point + os.path.sep)
				else:
					inStr = ''
					if sys.stdin.isatty():
						print(f"Partition {partition} cannot be mounted, what to do? (s/f/n)")
						print(f"s:  Skip {partition} \t:Skip this partition and continue mounting the rest ( default )")
						print(f"f:  Fix {partition} \t:Try to fix the partition and mount it again")
						print("n:  Exit")
						# Wait for user input with a 5 second timeout
						inStr = multiCMD.input_with_timeout_and_countdown(5)
					if (not inStr) or inStr.lower().startswith('s'):
						skip(partition)
						continue
					elif inStr.lower().startswith('f'):
						fix_fs(partition)
						run_command_in_multicmd_with_path_check(_dd_source_mount_command(partition, target_mount_point),strict=False)
						if os.path.ismount(target_mount_point):
							src_paths.append(target_mount_point + os.path.sep)
						else:
							skip(partition, ' after fixing')
							continue
					else:
						print("Exiting")
						raise RuntimeError("User requested stop: Exiting due to mount error")
			except RuntimeError:
				raise  # the operator's n
			except Exception as e:
				eprint(f"Source image mount error: Error mounting partition {partition}, skipping")
				print(e)
				left_out.append(partition)
				continue
	return src_str.strip('-')

def _present_sources(src_paths, exclude=None, absent=None):
	"""(the sources that are there, the ones that are not, each reported). An excluded name that is not there is left out, as
	it would be if it were: absent (a list) is given it."""
	# lstat: a dangling symlink is a source like any other, copied as a link (find lists them).
	found, missing = [], []
	for src in src_paths:
		try:
			os.lstat(src)
			found.append(src)
		except OSError as e:
			if exclude and is_excluded(os.path.abspath(src), exclude):
				if absent is not None:
					absent.append(src)
				continue
			missing.append(src)
			if isinstance(e, (FileNotFoundError, NotADirectoryError)):
				eprint(f"Source path not found: {src} does not exist{_expand_hint(src)}")
			else:
				# Nobody could look: it may well be there.
				eprint(f"Source path not found: {src} cannot be reached ({e.strerror})")
	return found, missing

def verify_src_path(src_paths: list, exclude=None, absent=None):
	"""Keep the sources that are there; returns those that are not (absent: _present_sources)."""
	src_paths[:], missing = _present_sources(src_paths, exclude, absent)
	if len(src_paths) == 0:
		raise RuntimeError("No source paths: No source paths specified, exiting")
	return missing

# True once this run read stdin as a list: stdin can then neither answer a prompt nor say whether a person is there.
_STDIN_HELD_LIST = False

class _Declined(RuntimeError):
	"""A removal's question that got no yes (_confirm)."""

def _confirm(question, stop):
	"""Ask question (y/n); anything but yes raises a 'User requested stop' (_Declined) with stop as its text. From stdin at a
	terminal; when stdin held the list (find ... | hpcp -rme), from /dev/tty. With neither, the same stop, saying why. A stop
	not acted on yet is, first: no question is asked of a run that was stopped."""
	_check_stop()
	if _STDIN_HELD_LIST:
		try:
			# Unbuffered bytes: a terminal cannot seek, which a buffered read-write file needs.
			with open('/dev/tty', 'r+b', buffering=0) as tty:
				tty.write((question + '\n').encode())
				answer = tty.readline().decode(errors='replace')
		except OSError as e:
			raise _Declined(f"User requested stop: {stop} as stdin held the source list and no terminal can be opened to ask ({e.strerror}); "
				"run it at a terminal, or give the list with -sfl FILE")
	else:
		if not sys.stdin.isatty():
			raise _Declined(f"User requested stop: {stop} as stdin is not a tty")
		print(question)
		try:
			answer = input()
		except EOFError:  # (Ctrl-D)
			answer = ''
	if not answer.lower().startswith('y'):
		raise _Declined(f"User requested stop: {stop}")

def _read_list_entries(file_list, stored=False):
	"""A list's non-empty entries as (names in order, exact). Bytes through os.fsdecode, so any file name works under any
	locale. Data holding a NUL byte is NUL-separated (find -print0, fd -0: a path cannot hold one) and exact; otherwise
	lines split on \\n alone, a trailing \\r kept (a name may end in one). A missing list file is reported and gives no entries.
	stored: a list hpcp wrote (-fl): always lines."""
	file_list_value = '' if file_list is None else str(file_list)
	if file_list_value in ('-', '/dev/stdin'):
		global _STDIN_HELD_LIST
		_STDIN_HELD_LIST = True
		# A stand-in stream without a binary side (a library caller's StringIO) gives text.
		binary = getattr(sys.stdin, 'buffer', None)
		data = binary.read() if binary is not None else os.fsencode(sys.stdin.read())
	elif not os.path.exists(file_list_value):
		eprint(f"File list not found: {file_list_value} does not exist")
		return [], False
	else:
		with open(file_list_value, 'rb') as f:
			data = f.read()
	exact = b'\0' in data and not stored
	names = data.split(b'\0' if exact else b'\n')
	def decode(name):
		try:
			return os.fsdecode(name)
		except UnicodeDecodeError:
			# Windows: file names are UTF-8 to Python, but a list written by other tools is in the locale's encoding.
			return name.decode(locale.getpreferredencoding(False), 'surrogateescape')
	return [decode(name) for name in names if name], exact

def load_file_list(file_list):
	"""A stored list (-fl) as a set, for comparing: entries stripped of surrounding whitespace."""
	return frozenset(entry.strip() for entry in _read_list_entries(file_list, stored=True)[0] if entry.strip())

class _ListedSource(str):
	"""A source path that came from a list (-sfl, stdin): the path as given, plus landing, where it goes below each
	destination. Travels through src_paths as any other path; _source_dest reads it. See _list_landing."""
	__slots__ = ('landing',)

def _list_landing(path):
	"""The path a list entry keeps below the destination, as rsync --files-from and cp --parents: normalised, without a
	drive, a leading '/' or './', and without any '..', so it never leaves the destination. '' lands at the destination."""
	path = os.path.splitdrive(os.path.normpath(path))[1]
	return os.sep.join(part for part in path.split(os.sep) if part not in ('', os.curdir, os.pardir))

def _implied_parents(src):
	"""(source directory, its landing) for the directories above a _ListedSource's landing, deepest first."""
	landing, source = src.landing, os.path.normpath(src)
	while True:
		landing, source = os.path.dirname(landing), os.path.dirname(source)
		if not landing:
			return
		yield source, landing

def _sources_text(src_paths):
	"""Sources as a log line names them: a list can hold hundreds of thousands."""
	return f'{len(src_paths)} sources' if len(src_paths) > 20 else pformat(list(src_paths))

def _has_listed(src_paths):
	return any(isinstance(src, _ListedSource) for src in src_paths)

def load_source_list(file_list, as_named=False):
	"""A list of sources as _ListedSources, in list order. Hand-written lines stay forgiving: a line with surrounding
	whitespace (a CRLF list's \\r too) is the exact name when that exists, else the name without its \\r, else the stripped one (a
	NUL-separated list is exact). as_named (a run that removes): each line is the name it holds, whether that is there or not: the
	stripped one can be another's. Entries are not expanded."""
	names, exact = _read_list_entries(file_list)
	sources = []
	for name in names:
		if not (exact or as_named) and name != name.strip() and not os.path.lexists(name):
			line = name[:-1] if name.endswith('\r') else name
			name = line if os.path.lexists(line) else name.strip()
			if not name:
				continue
		source = _ListedSource(_one_root(name))
		source.landing = _list_landing(name)
		sources.append(source)
	return sources

def _without_dot_names(src_paths, move=False):
	"""The sources of a removal without those whose last name is '.' or '..', each reported: rm refuses both, and a shell's .* gives
	them (bash before 5.2: EL7 to EL9), as find gives its '.'. Before _without_covered_sources, where '.' stands for all below it.
	move: the sources of a move, without those whose last name is '..' alone, as mv refuses them; '.' is what a directory holds."""
	refused, takes = ((os.pardir,), "a move takes no '..', as mv") if move else ((os.curdir, os.pardir), "a removal takes no '.' or '..', as rm")
	kept = []
	for src in src_paths:
		if os.path.basename(src.rstrip(os.sep)) in refused:
			eprint(f"Remove skipped: not {'moving' if move else 'removing'} {src}: {takes}; name the directory itself")
		else:
			kept.append(src)
	if not kept:
		raise RuntimeError(f"No source paths: nothing is {'moved' if move else 'removed'}")
	return kept

def _as_the_kernel_reads(src):
	"""Source src in the one spelling that a destination (get_dest_from_path) and an exclude (format_exclude) have too, where it begins
	with '/': '/data//out' and '/data/bin/../out' are /data/out. Where a '..' in it comes after a link, the path that the kernel finds
	there (as cp and rm do), which is not what the text says. (_in_words_of spells the excludes as any other is written.)"""
	named = src.rstrip(os.sep) or os.sep
	head, name = os.path.split(named)
	if os.pardir in src and os.pardir in named.split(os.sep) and _path_identity(os.path.abspath(named)) != _path_identity(named):
		path = os.path.abspath(os.path.join(os.path.realpath(head), name))
	elif os.name == 'posix' and src.startswith('/'):
		path = os.path.normpath(src)
	else:
		return src
	# (With a slash where the source gives no name to land under: '..', or one written with it.)
	if (src != named or name in (os.curdir, os.pardir)) and not path.endswith(os.sep):
		path += os.sep
	if path == src:
		return src
	if isinstance(src, _ListedSource):
		path = _ListedSource(path)
		path.landing = src.landing
	return path

def _without_covered_sources(src_paths):
	"""src_paths without a list's repeats and the entries a directory listed above them already covers (plain find lists
	both), in order. Only by their spelling, so a covered entry would land where its directory's copy puts it anyway. A
	symlink to a directory covers nothing: it is copied as a link, unless the list also names entries below it
	(find -L lnk): those land in a directory of its name, which the link would only get in the way of, so the link goes."""
	listed = {os.path.normpath(src) for src in src_paths if isinstance(src, _ListedSource)}
	directories, links = set(), set()
	for path in listed:
		if os.path.isdir(path):
			(links if os.path.islink(path) else directories).add(path)
	def covered(path):
		if path == os.curdir:
			return False
		while True:
			parent = os.path.dirname(path)
			if parent == path:
				return False
			if not parent:
				# Relative: '.' holds it unless it climbs out of '.' ('../x').
				return os.curdir in directories and path != os.pardir
			if parent in directories:
				return True
			path = parent
	opened = set()
	if links:
		for path in listed:
			parent = os.path.dirname(path)
			while parent and parent != path:
				if parent in links:
					opened.add(parent)
				path, parent = parent, os.path.dirname(parent)
	kept, seen = [], set()
	for src in src_paths:
		if isinstance(src, _ListedSource):
			path = os.path.normpath(src)
			if path in seen or path in opened or covered(path):
				continue
			seen.add(path)
		kept.append(src)
	return kept

# shlex.quote's safe set: a word of only these needs no quotes
_SHELL_SAFE = re.compile(r'[\w@%+=:,./-]', re.ASCII)

def _shell_word(path):
	"""path as one word a POSIX shell (bash, sh, zsh) reads back as path, for a hint's command that an operator pastes: as it
	is when every character is shlex's safe set or a non-ASCII one the output's encoding shows; in single quotes (' as '\\'')
	when nothing in it is a control character or a character the output cannot show; else in $'...' with each byte outside
	printable ASCII as a three-digit octal escape (coreutils' shell-escape form; bash, ksh and zsh read it, dash 0.5.12 does
	not). A name that is not UTF-8 is spelled by its own bytes, never by Python's \\udcXX escapes."""
	encoding = getattr(sys.stdout, 'encoding', None) or 'ascii'
	def shows(character):
		if not character.isprintable():
			return False
		try:
			character.encode(encoding)
		except (UnicodeError, LookupError):
			return False
		return True
	if path and all(_SHELL_SAFE.match(character) or (ord(character) > 127 and shows(character)) for character in path):
		return path
	if all(shows(character) for character in path):
		return "'" + path.replace("'", "'\\''") + "'"
	spelled = []
	for byte in os.fsencode(path):
		if byte == 0x27:
			spelled.append("\\'")
		elif byte == 0x5c:
			spelled.append('\\\\')
		elif 0x20 <= byte < 0x7f:
			spelled.append(chr(byte))
		else:
			spelled.append('\\%03o' % byte)
	return "$'" + ''.join(spelled) + "'"

class _CannotSearch(RuntimeError):
	"""A refusal: directory cannot be searched. link: the last link on the path that was asked about. It is named when the
	directory is on the way to where it leads: the operator's way out is then the link, as the directory can belong to anyone."""
	def __init__(self, directory, reason):
		super().__init__(directory, reason)
		self.directory, self.reason, self.link = directory, reason, None
	def __str__(self):
		if self.link and _same_or_below(os.path.realpath(self.link), self.directory):
			return (f'Destination clash: {self.link} leads to {os.path.realpath(self.link)}, and {self.directory} on the way cannot be '
				f'searched ({self.reason}), so a clash could hide there; nothing is copied or removed. '
				f'To let it through: rm {_shell_word(self.link)}, or, as its owner, chmod u+rx {_shell_word(self.directory)}')
		return (f'Destination clash: {self.directory} cannot be searched ({self.reason}), so a link in it could hide a clash; '
			f'nothing is copied or removed. To let it through: chmod u+rx {_shell_word(self.directory)}')

def _last_link(path):
	"""The last symlink on the way down the absolute path, as far as it can be followed, or None."""
	found, current = None, os.sep
	for part in path.split(os.sep):
		current = os.path.join(current, part)
		try:
			if stat.S_ISLNK(os.lstat(current).st_mode):
				found = current
		except OSError:
			break
	return found

class _RealPlaces:
	"""Where paths really are, for one run. The one answer for every check that compares a source with a destination: a
	directory is looked at once (a lstat) and known by what it is, so a bind mount of it or another case of its name is the
	same place; below a destination nothing is followed (landing), so no file costs a stat of its own, however many a list
	names."""
	def __init__(self):
		self.directories = {}
		self.identities = {}
		# Below a destination: {spelled path: (real path, whether the resolution ended above or at it)} (landing).
		self.below = {}
		# The spellings the run has of a name in a directory ({(folded directory, folded name): {spelling: None}}), and what
		# each directory said about them (_names).
		self.kin = {}
		self.answers = {}
		self.folds = {}
	def directory(self, path):
		"""os.path.realpath(path) for an absolute path, by each directory on the way once, with one name for one directory.
		It need not exist."""
		try:
			return self._walk(path)
		except _CannotSearch as e:
			e.link = _last_link(path)
			raise
	def _walk(self, path):
		known, below = self.directories, []
		while path not in known:
			parent = os.path.dirname(path)
			if parent == path:
				known[path] = path
				break
			below.append(path)
			path = parent
		real = known[path]
		for path in reversed(below):
			parent, real = real, os.path.join(real, os.path.basename(path))
			# Set first: a loop of links ends here.
			known[path] = real
			try:
				st = os.lstat(real)
			except PermissionError as e:
				raise _CannotSearch(parent, e.strerror)
			except OSError:
				continue
			if stat.S_ISLNK(st.st_mode):
				real = known[path] = self._walk(os.path.realpath(real))
			elif stat.S_ISDIR(st.st_mode):
				real = known[path] = self.identities.setdefault((st.st_dev, st.st_ino), real)
		return real
	def place(self, path):
		"""Where the file or link path is: its real parent and its own name. A link is its own place."""
		parent, name = os.path.split(path)
		return os.path.join(self.directory(parent), name)
	def landing(self, root, path, whole=False):
		"""Where a copy to path, root or below it, really writes: root as directory() gives it (a destination the operator named is
		followed, as cp follows it), then each directory below it by lstat, known by what it is as _walk knows it. A link, a node,
		a file or a missing name there ends the resolution and the rest is spelled as is: nothing below a destination is followed
		(a link there is replaced, _dest_directory), so nothing below it exists yet. whole: path is a directory, resolved too; else
		its last name is its own."""
		root = root.rstrip(os.sep) or os.sep
		path = path.rstrip(os.sep) or os.sep
		real = self.directory(root)
		if path == root:
			return real
		rest = path[len(root.rstrip(os.sep)) + 1:].split(os.sep)
		spelled, ended = root, False
		for part in rest if whole else rest[:-1]:
			spelled = os.path.join(spelled, part)
			known = self.below.get(spelled)
			if known is None:
				candidate = os.path.join(real, part)
				st = None
				if not ended:
					try:
						st = os.lstat(candidate)
					except OSError:
						# Not there, or a directory that cannot be searched: spelled as is. Nothing below it is followed, so no
						# link there can send a file elsewhere, and the directory sync gives it the source's mode first.
						pass
				if st is not None and stat.S_ISDIR(st.st_mode):
					known = (self.identities.setdefault((st.st_dev, st.st_ino), candidate), False)
				else:
					known = (candidate, True)
				self.below[spelled] = known
			real, ended = known
		return real if whole else os.path.join(real, rest[-1])
	def expect(self, paths):
		"""Paths the run will compare (same_place, bucket): each directory is then asked about all the spellings it gets of a
		name at once, one probe however many there are (_ask_names). A path compared without it is asked about too, later."""
		for path in paths:
			for _ in self._names(path, ask=False):
				pass
	def _names(self, path, ask=True):
		"""(name, its fold, its spelling where the directory it lands in reads it, the answer of that directory: (answers, why)
		of _ask_names) for each name on path, as far as it is read. The spelling is the first spelling of the name that the run
		has there and the directory takes for one name with it, or None when that cannot be asked; a name the run spells one
		way only is its own spelling, unasked, and has no answer. The directories are those of these spellings, or the nearest
		that exists, as a new one takes after that. Each name is remembered as one the run spells there."""
		real = os.sep if path.startswith(os.sep) else ''
		folded = real
		for name in path.split(os.sep):
			if name in ('', os.curdir, os.pardir):
				real = os.path.join(real, name)
				continue
			fold = self.folds.get(name)
			if fold is None:
				fold = self.folds[name] = _folded(name)
			kin = self.kin.setdefault((folded, fold), {})
			kin.setdefault(name, None)
			spelling, answer = name, None
			if ask and len(kin) > 1:
				answer = self._answer(real or os.curdir, folded, fold, kin)
				spelling = answer[0].get(name)
			yield name, fold, spelling, answer
			real = os.path.join(real, name if spelling is None else spelling)
			folded = folded + os.sep + fold
	def _answer(self, directory, folded, fold, kin):
		"""What directory, or the nearest that exists, says about the spellings kin, which the run has there: asked once, and
		again with them all when the run has a new one (in their order, so a spelling's answer stays)."""
		key = (directory, folded, fold)
		answer = self.answers.get(key)
		if answer is None or answer[2] != len(kin):
			while directory not in (os.sep, os.curdir) and not os.path.isdir(directory):
				directory = os.path.dirname(directory) or os.curdir
			answer = self.answers[key] = _ask_names(directory, list(kin)) + (len(kin),)
		return answer
	def bucket(self, path):
		"""A key that two paths share whenever same_place may take them for one (True or None), so that what may meet path is
		found at once: the spellings that the directories read, up to a name of which the run has a spelling that cannot be
		asked about, and from there the folded path."""
		key = []
		for _, _, spelling, answer in self._names(path):
			if answer is not None and answer[1]:
				return tuple(key) + (None, _folded(path))
			key.append(spelling)
		return tuple(key)
	def same_place(self, first, second):
		"""Do landings first and second, spelled differently and folding alike (_folded), lead to one file? True, False, or None
		when that cannot be asked (cannot_ask says why). Each name where they differ is asked about in the directory it lands in
		(_names)."""
		self.expect((first, second))
		for one, other in itertools.zip_longest(self._names(first), self._names(second)):
			if one is None or other is None:
				return False
			if one[0] != other[0]:
				if None in (one[2], other[2]):
					return None
				if one[2] != other[2]:
					return False
		return True
	def cannot_ask(self, first, second):
		"""Why same_place(first, second) could not answer."""
		for one, other in zip(self._names(first), self._names(second)):
			if one[0] != other[0] and None in (one[2], other[2]):
				return '; '.join(dict.fromkeys(one[3][1][name] for name in (one[0], other[0]) if name in one[3][1]))
		return 'the destination cannot be asked'

def _identity_or_none(path):
	"""(st_dev, st_ino) of what path leads to, or None when it cannot be stat'ed."""
	try:
		st = os.stat(path)
		return st.st_dev, st.st_ino
	except OSError:
		return None

def _inside_destinations(src_paths, dests, places):
	"""(src_paths without the list entries that lie inside a destination and the arguments that are one, how many entries
	that were, the paths of the destinations that a kept directory holds, as its walk spells them, those arguments). An entry inside a destination (or the
	destination itself) stays where it is: copying it onto its own place is nothing, and moving it would destroy it.
	Absolute entries always stay. A relative entry is copied (cd overlay; find etc | hpcp -d ..) only when it and the
	working directory share a directory strictly inside every destination that holds the entry (by each spelling of the
	entry: as given and by its real parent), and its landing is neither the entry nor below it: then it lands in another place, however it is spelled, and a second run
	finds the same. A directory that holds the destination (find . | hpcp -d out, hpcp . -d out/) is kept: the walk below it
	must leave the destination out (_exclude_roots), or it would read files other sources are writing. A directory named as
	an argument that is a destination (hpcp * -d backup/) goes, as a list entry does: it would land below itself. 'a/' has
	no name to land under, so it lands on itself, a thing _settle_destinations judges."""
	roots = set()
	for dest in dests:
		roots.update((os.path.abspath(dest), places.directory(os.path.abspath(dest))))
	prefixes = tuple(root.rstrip(os.path.sep) + os.path.sep for root in roots)
	root_ids = {_identity_or_none(os.path.abspath(dest)) for dest in dests} - {None}
	kept, skipped, holding, left_out = [], 0, set(), []
	try:
		real_cwd = os.path.realpath(os.getcwd())
	except OSError:
		real_cwd = None
	for src in src_paths:
		path = os.path.abspath(src)
		directory = os.path.isdir(path) and not os.path.islink(path)
		spellings = (path, places.directory(path) if directory else places.place(path))
		if isinstance(src, _ListedSource) and any(spelling in roots or spelling.startswith(prefixes) for spelling in spellings):
			if os.path.isabs(src) or not _lands_elsewhere(spellings, src.landing, roots, real_cwd):
				if directory and any(spelling in roots for spelling in spellings):
					# The destination itself, named by a list as by an argument: all that is in it belongs to that source (-rme checks nothing).
					left_out.append(path)
				else:
					skipped += 1
				continue
		if directory and not isinstance(src, _ListedSource) and any(places.directory(os.path.abspath(dest)) == spellings[1] and
				_source_dest(src, dest) != os.path.abspath(dest) for dest in dests):
			left_out.append(path)
			continue
		if not directory and os.path.islink(path) and _identity_or_none(path) in root_ids:
			# A link to the destination, named or listed, is that destination: copied, it would be a link to its own directory,
			# and -rme would keep all that it leads to. Asked by identity: a link whose way cannot be searched is not the
			# destination, and is copied as a link.
			left_out.append(path)
			continue
		if directory:
			# Named as this entry's walk will spell it, whichever spelling of the entry holds the destination; a spelling
			# the directory takes for the entry's own counts too (FUSE exFAT gives D and d numbers of their own).
			for spelling in spellings:
				above = spelling.rstrip(os.path.sep) + os.path.sep
				depth = len(spelling.rstrip(os.path.sep).split(os.path.sep))
				for root in roots:
					if root.startswith(above):
						holding.add(path.rstrip(os.path.sep) + os.path.sep + root[len(above):])
						continue
					rest = root.rstrip(os.path.sep).split(os.path.sep)[depth:]
					if not rest:
						continue
					answer = _holds_in_another_spelling(spelling, root, places)
					if answer is None:
						head = os.path.sep.join(root.split(os.path.sep)[:depth])
						raise RuntimeError(f'Invalid arguments: {root} may lie inside the source {path}, and the destination cannot be asked: '
							f'{places.cannot_ask(head, spelling.rstrip(os.path.sep))}; nothing is copied or removed')
					if answer:
						holding.add(path.rstrip(os.path.sep) + os.path.sep + os.path.sep.join(rest))
		kept.append(src)
	return kept, skipped, holding, left_out

def _holds_in_another_spelling(directory, path, places):
	"""Is path, or what lies below it, inside directory (both real paths) under another spelling of directory, one that folds
	like it (_folded) and that the destination takes for it? True, False, or None when it cannot be asked (cannot_ask says
	why). One probe per pair whose folds meet and whose spellings do not: none in a run with no such pair. The one answer
	of the walk's check (_inside_destinations) and the move's (_settle_destinations)."""
	directory = directory.rstrip(os.sep) or os.sep
	head = os.sep.join(path.split(os.sep)[:len(directory.split(os.sep))])
	if head == directory or _folded(head) != _folded(directory):
		return False
	return places.same_place(head, directory)

def _lands_elsewhere(spellings, landing, roots, real_cwd):
	"""True when a relative list entry that lies inside a destination is still copied (see _inside_destinations)."""
	prefixes = [root.rstrip(os.path.sep) + os.path.sep for root in roots]
	for spelling in spellings:
		# Each spelling is judged against the destinations that hold it: a path that is inside by its given spelling and
		# outside by its real one (through a link) still has to part from the destination.
		inside = spelling.rstrip(os.path.sep) + os.path.sep
		for prefix in prefixes:
			if inside.startswith(prefix):
				try:
					shared = os.path.commonpath((spelling, real_cwd)).rstrip(os.path.sep) + os.path.sep
				except ValueError:
					# The working directory is on another drive (Windows): nothing to part from.
					return False
				if not shared.startswith(prefix) or shared == prefix:
					return False
	for root in roots:
		lands = os.path.normpath(os.path.join(root, landing)).rstrip(os.path.sep) + os.path.sep
		if any(lands.startswith(spelling.rstrip(os.path.sep) + os.path.sep) for spelling in spellings):
			return False
	return True

def _exclude_roots(exclude, roots):
	"""exclude, and the paths roots (see _inside_destinations) as patterns: a listing leaves them, and all below, out."""
	return frozenset(exclude or ()) | {glob.escape(root) for root in roots}

def _without_own_image(src_paths, own, exclude):
	"""(src_paths without a source that is one of own, exclude with the rest of own left out of each source that holds it, whether a
	source was or held one of its files): own is this run's -di image, its files and what it is mounted on, which its own copy
	never holds. A pattern spells a path as the walk of the source that holds it does, a source reached through a link included
	(a list's entries by their own spelling)."""
	spellings = {spelled(path) for path in own for spelled in (os.path.abspath, os.path.realpath)}
	holders = {}
	for path in spellings:
		for parent in _path_and_parents(os.path.dirname(path)):
			holders.setdefault(parent, []).append(path)
	kept, left_out = [], set()
	for src in src_paths:
		top = os.path.abspath(src)
		if top in spellings:
			left_out.add(top)
			continue
		kept.append(src)
		for root in {top} if isinstance(src, _ListedSource) else {top, os.path.realpath(top)}:
			left_out.update(os.path.join(top, os.path.relpath(path, root)) for path in holders.get(root, ()))
	return kept, _exclude_roots(exclude, left_out) if left_out else exclude, any(map(os.path.isfile, left_out))

def _trim_source_paths(paths, src):
	"""trim_paths for one source of a stored list (-fl): entries are named where the copy lands them, so a source from a
	list keeps its tree. Paths may carry a ':<digest>' tail, so relative to the directory above src."""
	if not isinstance(src, _ListedSource):
		return trim_paths(paths, src)
	base = os.path.normpath(src)
	if not src.landing:
		return {os.path.relpath(path, base) for path in paths}
	parent = os.path.dirname(src.landing)
	return {os.path.join(parent, os.path.relpath(path, os.path.dirname(base))) for path in paths}

def _stored_names(lines):
	"""Every name a line of a stored list (-fl) may mean, so that none of them is taken for extra: the line, stripped of
	surrounding whitespace as well (a name may have some, a hand-edited line may add it), and each part of either before a
	':' (a stored line is 'name:digest', or 'link:target'; a name may hold a ':' itself). Wrongly keeping a file is the
	safe mistake."""
	names = set()
	for line in lines:
		for text in (line, line.strip()):
			if not text:
				continue
			names.add(text)
			colon = text.find(':')
			while colon != -1:
				names.add(text[:colon])
				colon = text.find(':', colon + 1)
	return frozenset(names)

def _write_list(file_list, data):
	"""data into file_list, whole or not at all: into a new file beside it, renamed over it (over what a link leads to), with the old
	file's owner, group and mode. Written as it is, in place: what is no regular file, or is a stream of this process by its name
	(/dev/stdout, a script's own log), a file this run may not write (which says so) or whose owner, group or mode it cannot give,
	and one that lies where no file can be made or renamed."""
	target = os.path.realpath(file_list)
	beside = os.path.join(os.path.dirname(target), _TEMP_PREFIX + uuid.uuid4().hex)
	old = fd = None
	with contextlib.suppress(OSError):
		old = os.stat(target)
	if ((old is None or stat.S_ISREG(old.st_mode) and os.access(target, os.W_OK))
			and not os.path.abspath(file_list).startswith(('/dev/std', '/dev/fd/', '/proc/'))):
		try:
			fd = os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o666)
		except OSError as e:
			if old is not None and e.errno in (errno.ENOSPC, errno.EDQUOT):
				raise  # in place, it would cost the old list and have no room for the new one
	if fd is not None:
		try:
			with os.fdopen(fd, 'wb') as f:
				f.write(data)
				alike = old is None or os.name != 'posix'
				if not alike:
					with contextlib.suppress(OSError):
						os.fchown(f.fileno(), old.st_uid, old.st_gid)
						os.fchmod(f.fileno(), stat.S_IMODE(old.st_mode))
						alike = True
			if alike:
				with contextlib.suppress(OSError):
					os.replace(beside, target)
					return
		finally:
			with contextlib.suppress(OSError):
				os.unlink(beside)
	with open(file_list, 'wb') as f:
		f.write(data)

def store_file_list(file_list, src_paths: list, single_thread=False, max_workers=multiprocessing.cpu_count(), verbose=False,
					files_per_job=1, compare_file_list=False, remove_extra=False, parallel_file_listing=False, exclude=None,
					diff_file_list=None,tar_diff_file_list = False, src_str=None,append_hash=True,full_hash=False,remove_force=False,unread=0):
	"""
	Process a file list by performing various operations such as removing extra files, getting file lists from source paths,
	comparing file lists, and writing the final file list to a file.

	Args:
		file_list (str): The path to the file list.
		src_paths (list): A list of source paths from which to get the file list.
		single_thread (bool, optional): Whether to use a single thread for file operations. Defaults to False.
		max_workers (int, optional): The maximum number of worker processes to use for parallel file listing. Defaults to 4 times the number of CPU cores.
		verbose (bool, optional): Whether to print verbose output. Defaults to False.
		files_per_job (int, optional): The number of files to process per job when removing extra files. Defaults to 1.
		compare_file_list (bool, optional): Whether to compare the file list with the source paths. Defaults to False.
		remove_extra (bool, optional): Whether to remove extra files from the file list. Defaults to False.
		remove_force (bool, optional): -rf: remove the extra files without asking. Defaults to False.
		parallel_file_listing (bool, optional): Whether to use parallel file listing. Defaults to False.
		exclude (str, optional): A pattern to exclude files from the file list. Defaults to None.
		unread (int, optional): How many of the run's sources (or lists of them) are missing or could not be read, each already an
			error: a list is not written without them. Defaults to 0.

	Returns:
		None
	"""

	if os.name == 'nt' and not file_list.endswith('_file_list.txt'):
		file_list += '_file_list.txt'
	if remove_extra:
		print('-' * 80)
		if file_list not in ('-', '/dev/stdin') and not os.path.exists(file_list):
			# Nothing is known of what belongs: every file would be extra.
			eprint(f"File list not found: {file_list} does not exist, not removing extra files")
			raise _Finished("Not removing extra files, exiting")
		file_list_file = _stored_names(_read_list_entries(file_list, stored=True)[0])
		# Not with a source from a list: the stored names keep the list's tree, and this comparison would take them all for
		# extra.
		if len(src_paths) == 1 and not _has_listed(src_paths):
			# file_list_file already holds trimmed (relative) paths, so we don't
			# pass src_paths -- entries are used as-is for the comparison.
			remove_extra_files(file_list_file, [src_paths[0]], max_workers, verbose, files_per_job, single_thread, exclude=exclude, parallel_file_listing=parallel_file_listing,
				remove_force=remove_force)
			print('-' * 80)
		else:
			print("Currently only supports removing extra files for a single src_path, given as an argument, when using file_list")
		raise _Finished("Completed removing extra files, exiting")
	if compare_file_list or diff_file_list:
		# This means we have a file_list and a src_path so we compare them
		print(f"Comparing file list from {_sources_text(src_paths)} with {file_list}")
		if diff_file_list == 'auto':
			if not src_str:
				src_str = '-'.join([os.path.basename(os.path.realpath(src)) for src in src_paths])
			diff_file_list = _own_list_name(src_str, os.path.basename(os.path.realpath(file_list)), tar_diff_file_list)
		workers = 1 if single_thread else max_workers
		new_map = {}
		for src in src_paths:
			new_map.update(_source_entry_map(src, exclude=exclude, max_workers=workers, parallel_file_listing=parallel_file_listing))
		states = _states_for_paths(set(new_map.values()), full_hash=full_hash, max_workers=workers)
		new_states = {key: states[path] for key, path in new_map.items()}
		new_entries = {key: _value_from_state(state) for key, state in new_states.items()}
		base_entries = _parse_file_list_lines(load_file_list(file_list), live_keys=new_entries)
		print(f"Number of entries in src: {len(new_entries)}")
		print(f"Number of entries in {file_list}: {len(base_entries)}")
		report_changes(_rows_from_list_entries(new_entries, base_entries, new_states), diff_file_list, tar_diff_file_list)
	else:
		fileList = set()
		error_start = len(ERRORS)
		for src in src_paths:
			files, links, _,folders  = get_file_list(src, max_workers=max_workers, exclude=_in_words_of(src, exclude),append_hash=append_hash,full_hash=full_hash,parallel_file_listing=parallel_file_listing)
			fileList.update(_trim_source_paths(files, src))
			fileList.update(_trim_source_paths(links, src))
			fileList.update([folder_path + os.path.sep for folder_path in _trim_source_paths(folders, src)])
			if isinstance(src, _ListedSource):
				fileList.update(landing + os.path.sep for _, landing in _implied_parents(src))
		print(f"Number of files: {len(fileList)}")
		hidden = unread + sum(_is_failure(error) and not isinstance(error, _NameKept) for error in ERRORS[error_start:])
		if hidden:
			eprint(f'Listing error: {file_list} is not written: the {hidden} error(s) above hide a part of the tree, and a list without '
				'it would pass for the whole (-rme); fix them, or leave those paths out (a directory by its name with -e, a source off the command line)')
			return
		print(f"Writing file list to {file_list}")
		# sort the file list
		fileList = natural_sort(fileList)
		# Bytes, as _read_list_entries reads them: a name that is not UTF-8 goes back as it came.
		_write_list(file_list, b''.join(os.fsencode(file + '\n') for file in fileList))

def _is_filesystem_root(path):
	"""True when path is / itself, by device and inode (a bind mount of / too), as rm's --preserve-root checks; a
	symlink to / is just a link."""
	try:
		return not os.path.islink(path) and os.path.samestat(os.stat(path), os.stat(os.sep))
	except OSError:
		return False

def process_remove(src_paths: list,single_thread = False, max_workers = multiprocessing.cpu_count(),verbose = False,
				  files_per_job = 1, remove_force = False,exclude=None,batch = False,parallel_file_listing=False,count_bytes=False):
	"""-rm without a destination: remove the source trees; excluded paths stay, with the directories holding them.
	Each source is pinned (_path_identity) before the confirmation prompt, and everything is removed by directory
	descriptors from it without following symlinks: a source replaced, or a directory in it swapped for a symlink,
	while this runs (a tree other users can write to; this often runs as root) is not removed from, and is reported.
	Serially, one descriptor walk per source (_remove_tree_fd); with -pfl, pool jobs empty one directory each
	(_remove_trees_parallel) before that walk; with -rwloff, the trees are listed first and the listed files removed
	in pool jobs (_remove_listed_files). All sources are removed together, so batch (-b) changes nothing here. -F
	(FILES_RATE_LIMIT) paces the unlinks.

	Returns None, or with count_bytes (for a program that calls this; the command line has no flag for it) the bytes freed:
	the allocated size (_allocated_size: what du counted, a sparse file's blocks and not its length) of each file, link or
	other entry whose last name it unlinked, so a file with another name outside the removal counts nothing and one with
	several names inside it counts once, while no other process adds or removes a name of a file being removed
	(_tally_shared). Each unlink has one lstat just before it. A walk in this process counts an entry its lstat shows with
	one name (st_nlink 1). Pool jobs (-pfl, -rwloff) unlink every name, as they do uncounted, count an entry of one name,
	and report each name of a file with more; this process counts that file once as many of its names have gone as the
	most any pool job's lstat saw (_tally_shared), keeping a record of the file until then. Such a file mostly keeps it (one at most) to
	the end of the call: one with a name outside the removal never gets there, and one whose names all go mostly has its
	last name counted where it is unlinked (seen alone, st_nlink 1) and not reported. An entry whose lstat fails (an I/O error; not a name already gone) is left by its pool job and looked at
	again by the walk after; a descriptor walk whose look fails unlinks it uncounted, and ERRORS names it (a walk by path,
	with no directory descriptors, keeps it and reports it).
	Directories count nothing (XFS frees a directory's blocks as it is emptied, before its rmdir, so no reading of a
	directory gives one total both serially and pooled), and blocks still held elsewhere (a file held open, a snapshot, a
	shared extent) are not told apart. What it does not unlink counts nothing (excluded, gone before its turn, an unlink
	that failed); a pool job that crashed leaves the count short, and ERRORS names it; a stop raises, with no figure, and
	so can a killed worker (its pool breaks, and the next job handed to it raises BrokenProcessPool). Without count_bytes
	nothing more is read than before."""
	below = {}  # {(a directory, whether a list gave the source in it, whether from '/'): whether an exclude keeps what is in it}
	def kept(src, path):
		"""Whether an exclude keeps source src (path, absolute): by its own name, or by a directory it lies in: one that an absolute
		pattern names, and for an entry of a list one that any pattern names on the way the list spells (find run -type f | hpcp
		-rf -e keep). Not for a source the operator typed: hpcp -rf /srv/tmp/proj -e tmp is about a tmp in proj."""
		listed = isinstance(src, _ListedSource)
		directory = os.path.dirname(path)
		key = directory, listed, os.path.isabs(src)
		if key not in below:
			below[key] = (_in_excluded_place(directory, exclude) or
				listed and _excluded_or_below(directory, exclude, None if os.path.isabs(src) else os.getcwd(), directory=True))
		return below[key] or is_excluded(path, exclude, os.path.isdir(path) and not os.path.islink(path))
	# [bytes, the tally of files with other names whose names pool jobs unlinked (_tally_shared)]
	freed = [0, {}] if count_bytes else None
	processedPaths = []
	for src in src_paths:
		if not os.path.lexists(src):
			continue
		# 'src/' is src itself ('ln/' the link ln, as the copy names it).
		path = os.path.abspath(_as_the_kernel_reads(src))
		if _is_filesystem_root(path):
			raise RuntimeError(f'Invalid arguments: -rm will not remove the filesystem root ({src}), as rm --preserve-root')
		if exclude and kept(src, path):
			print(f'Skipping excluded path: {path}')
		else:
			processedPaths.append(path)
	source_ids = _source_identities(processedPaths)
	print(f"Removing files from {_sources_text(processedPaths)} with {max_workers if not single_thread else '1'} workers")
	error_start = len(ERRORS)
	if not remove_force:
		_confirm("Do you want to continue? (y/n)", "Not removing files")
	print('-'*80)
	start_time = time.monotonic()
	rate_limiter = _new_rate_limiter()
	progress = _RemoveProgress(rate_limiter)
	removed = 0
	trees = []
	for path in processedPaths:
		if os.path.isdir(path) and not os.path.islink(path):
			trees.append(path)
			continue
		_file_list_rate_limit(rate_limiter)
		if _remove_one_listed(path, source_ids[path], '.', freed):
			removed += 1
		# Files named as arguments (-rm dir/*) are no walk's entries: this loop shows the line too.
		if time.monotonic() >= progress.due:
			progress.show(os.path.dirname(path), removed)
	progress.files = removed
	parallel = not single_thread and max_workers > 1
	if trees and parallel and not REMOVE_FILES_WHILE_LISTING:
		# -rwloff: list everything first, then remove the listed files in pool jobs.
		pairs = []
		for root in trees:
			files, links, _, _ = get_file_list(root, max_workers=max_workers, exclude=exclude, parallel_file_listing=parallel_file_listing, drop_cache=True)
			pairs.extend((path, root) for path in set(files) | set(links))
		# What a job could not remove the walk below meets again, and reports once (9.95 reported it twice).
		removed += _remove_items(_items_below(pairs, {root: (root, source_ids[root], source_ids[root]) for root in trees}), single_thread, max_workers,
			verbose, files_per_job, report=False, freed=freed)
		# The walk's -F pace starts after the listing (its time is no credit); its Overall count goes on from the jobs'.
		rate_limiter = progress.rate_limiter = _new_rate_limiter()
		progress.files = progress.overall_before = removed
	elif trees and parallel and parallel_file_listing:
		removed += _remove_trees_parallel([(root, source_ids[root]) for root in trees], max_workers, exclude, rate_limiter, progress, freed)
	for root in trees:
		count, _, errors = _remove_tree_fd(root, source_ids[root], exclude, remove_files=True, rate_limiter=rate_limiter, progress=progress,
			freed=freed)
		removed += count
		# (The first line ends the frame's line where stderr is stdout's file: _error_line.)
		for path, e in errors:
			_report_unremoved(path, e)
	# A stop's way out ends the line in get_rc_from_error.
	_end_line()
	print(f"Removed {removed} files and links from {pformat(processedPaths)} in {time.monotonic()-start_time:0.4f} seconds")
	print('-'*80)
	# A listing cached before (or by -rwloff) would show the removed trees.
	_get_file_list_cache.clear()
	# The -rwloff listing's copy notes (a special file, a path too long to list) are no errors here: the walk removes them.
	ERRORS[error_start:] = [error for error in ERRORS[error_start:] if not (error.startswith('Special file skipped:')
		or (error.startswith('Listing error:') and error.endswith(': path longer than 4096 characters, not listed')))]
	return None if freed is None else freed[0]

_BELOW_FLAGS = _DIRECTORY_FLAGS | getattr(os, 'O_NOFOLLOW', 0)
# A parent only looked up in (its entry removed, or opened below it): O_PATH where there is one, so search permission
# is enough, as for shutil.rmtree (a drop box, mode 0333).
_PARENT_FLAGS = (getattr(os, 'O_PATH', 0) or os.O_RDONLY) | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_CLOEXEC', 0)
# A descriptor walk or cursor holds one directory descriptor a level: a tree deeper than the soft open-files limit
# (often 1024) needs more, so the soft limit is raised to the hard one (often 524288), where the platform allows.
# macOS's hard limit is often RLIM_INFINITY: macOS 26 takes that for the soft limit too (measured on 9.89), and where a macOS
# refuses it (setrlimit(2) says the soft limit may not pass kern.maxfilesperproc) the soft limit is raised to OPEN_MAX (10240,
# <sys/syslimits.h>), not left at its default 256 (the door's budget, half of it: 128 levels).
if resource is not None:  # (imported in the import header)
	try:
		_soft_nofile, _hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
		if _soft_nofile < _hard_nofile:
			try:
				resource.setrlimit(resource.RLIMIT_NOFILE, (_hard_nofile, _hard_nofile))
			except (ValueError, OSError):
				if sys.platform != 'darwin' or _soft_nofile >= 10240:
					raise
				resource.setrlimit(resource.RLIMIT_NOFILE, (min(10240, _hard_nofile), _hard_nofile))
	except (ValueError, OSError):
		pass

def _path_identity(path):
	"""(st_dev, st_ino) of path itself (a symlink is not followed), or None when it cannot be read."""
	try:
		st = os.lstat(path)
	except OSError:
		return None
	return (st.st_dev, st.st_ino)

def _directory_identity(path):
	"""_path_identity of path, a directory as opened: a filesystem mounted on entering it (an automount, an NFSv4
	submount not mounted yet) is mounted, so this is what the removal, which opens it (_open_source_root), finds there;
	lstat and stat do not mount one and report the directory below it. Anything else (a symlink, a file: one lstat), or
	a directory that cannot be opened: as _path_identity."""
	try:
		st = os.lstat(path)
	except OSError:
		return None
	if stat.S_ISDIR(st.st_mode):
		try:
			fd = os.open(path, _BELOW_FLAGS)
		except OSError:
			pass
		else:
			try:
				st = os.fstat(fd)
			except OSError:
				return None
			finally:
				os.close(fd)
	return (st.st_dev, st.st_ino)

def _source_identities(src_paths):
	"""{source as the copy names it (abspath: 'ln/' is the link ln): its _directory_identity}, taken before the copy."""
	return {os.path.abspath(src): _directory_identity(os.path.abspath(src)) for src in src_paths}

def _replaced(path):
	return OSError(errno.ESTALE, 'it was replaced since the copy listed it', path)

def _open_source_root(root, root_id):
	"""A descriptor of the source root directory, opened from its parent with O_NOFOLLOW and checked against root_id (its
	identity when the copy started): a root renamed away and replaced by a symlink or another directory raises (ELOOP,
	ESTALE) instead of leading the removal into the replacement. The parent is opened by the path as given."""
	if os.path.dirname(root) == root:
		fd = os.open(root, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_CLOEXEC', 0))
	else:
		parent_fd = os.open(os.path.dirname(root) or os.curdir, _PARENT_FLAGS)
		try:
			fd = os.open(os.path.basename(root), _BELOW_FLAGS, dir_fd=parent_fd)
		finally:
			os.close(parent_fd)
	st = os.fstat(fd)
	if root_id is None or (st.st_dev, st.st_ino) != tuple(root_id):
		os.close(fd)
		raise _replaced(root)
	return fd

def _parent_below(root, root_id, rel):
	"""(descriptor or None, name, identity or None) for entry rel below the source root. The descriptor is rel's
	directory, reached from the pinned root (_open_source_root) one component at a time with O_NOFOLLOW, so a directory
	swapped for a symlink since the copy listed it raises (ELOOP, ENOTDIR) instead of leading outside the source. rel
	'.' is the root itself, named in its parent (opened by the path as given), and must still have identity root_id.
	Without descriptor support (_DIR_FD_WALK) the descriptor is None and the paths are checked instead (open to a swap
	between the check and the use)."""
	if rel in ('', '.'):
		if not _DIR_FD_WALK:
			return None, os.path.basename(root), root_id
		parent = os.path.dirname(root) or os.curdir
		return os.open(parent, _PARENT_FLAGS), os.path.basename(root), root_id
	parent_rel, name = os.path.split(rel)
	if not _DIR_FD_WALK:
		if os.path.islink(root) or _path_identity(root) != (tuple(root_id) if root_id else None):
			raise _replaced(root)
		if os.path.realpath(os.path.join(root, parent_rel)) != os.path.normpath(os.path.join(os.path.realpath(root), parent_rel)):
			raise OSError(errno.ELOOP, 'a directory on the path is a symlink', os.path.join(root, rel))
		return None, name, None
	return _descend(_open_source_root(root, root_id), [] if parent_rel in ('', '.') else parent_rel.split(os.sep), _BELOW_FLAGS), name, None

def _remove_one_listed(root, root_id, rel, freed=None, shared=None):
	"""Unlink one listed entry relative to its directory's descriptor (_parent_below), never a directory. For the root
	itself (rel '.') and for platforms without descriptor support; _remove_listed_files does the rest. freed (process_remove's
	count_bytes): gains what the unlink frees, from the lstat this makes anyway (_count_unlinked; shared: a pool job's
	records). Its lstat failing reports the entry and keeps it, counted or not."""
	path = root if rel in ('', '.') else os.path.join(root, rel)
	fd = None
	try:
		fd, name, identity = _parent_below(root, root_id, rel)
		st = os.stat(name, dir_fd=fd, follow_symlinks=False) if fd is not None else os.lstat(path)
		if identity is not None and (st.st_dev, st.st_ino) != tuple(identity):
			raise _replaced(path)
		if stat.S_ISDIR(st.st_mode):
			return False
		if fd is not None:
			os.unlink(name, dir_fd=fd)
		else:
			os.unlink(path)
		if freed is not None:
			_count_unlinked(st, freed, shared)
		return True
	except FileNotFoundError:
		pass
	except OSError as exc:
		_report_unremoved(path, exc)
	finally:
		if fd is not None:
			os.close(fd)
	return False

def _report_rmdir_failed(path, exc):
	if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ESTALE):
		eprint(f'Remove directory failed: not removing {path}: it, or a directory on its path, is no longer what was listed ({exc.strerror})')
	else:
		eprint(f'Remove directory failed: {path}: {exc}')

def _report_unremoved(path, exc):
	if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ESTALE):
		eprint(f'Remove process exception: not removing {path}: it, or a directory on its path, is no longer what the copy listed ({exc.strerror})')
	else:
		eprint(f'Remove process exception:\n Deleting {path} generated an exception: {exc}')

def _unlink_failed(name, dir_fd, path, exc):
	"""Report a failed unlink, unless name is a directory (_is_directory_now): left as it is."""
	if not _is_directory_now(name, dir_fd, exc):
		_report_unremoved(path, exc)

def _unlink_counted(name, dir_fd, path, freed, shared=None):
	"""os.unlink(name, dir_fd=dir_fd) for process_remove's count_bytes, raising what it raises (a name already gone too), with
	one lstat just before it, counted once the unlink is done (_count_unlinked; shared: a pool job's records). An lstat that
	fails otherwise (an I/O error, a stale handle): a pool job (shared) leaves the entry, and the walk after the jobs looks
	again; the walk unlinks it uncounted, and once that is done ERRORS names it (path). Returns whether it unlinked."""
	try:
		st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
	except FileNotFoundError:
		raise
	except OSError as exc:
		if shared is not None:
			return False
		os.unlink(name, dir_fd=dir_fd)
		eprint(f'Remove process exception: removed {path} without reading its size, so the bytes freed may be short: {exc}')
		return True
	os.unlink(name, dir_fd=dir_fd)
	_count_unlinked(st, freed, shared)
	return True

def _count_unlinked(st, freed, shared=None):
	"""process_remove's count_bytes, for an entry just unlinked, from its lstat just before: its last name (st_nlink 1) adds
	its allocated size (_allocated_size) to freed[0]. A name of a file that had others: in a pool job (shared, the job's list)
	a record (the file, the names seen, the size) for the parent's tally (_tally_shared); in the parent (the files named as
	arguments, before any pool; the walk, after it) nothing: its other names go later, where the file is counted, or stay."""
	if st.st_nlink == 1:
		freed[0] += _allocated_size(st)
	elif shared is not None:
		shared.append(((st.st_dev << 64) | st.st_ino, st.st_nlink, _allocated_size(st)))

def _tally_shared(freed, records):
	"""In process_remove's process, for count_bytes: records from pool jobs (_count_unlinked: the file, the names its lstat
	saw, its allocated size; one for each name they unlinked of a file that had others then) go into freed[1], {file: the most
	names seen << 32 | names gone}. A file's size joins freed[0] once as many of its names have gone as the most seen, and its
	entry goes; one that never gets there stays to the end: a name kept outside the removal or excluded, or a last name that a
	job or the walk saw alone (st_nlink 1) and counted there, with no record, which is how a file whose names all go mostly
	ends (a record that arrives after its file was counted starts an entry that stays too: one entry a file at most).
	Whatever the order of the looks, the unlinks and the
	arrivals, a file whose names all go counts once (here, or where a job or the walk saw its last name) and one with a name
	kept counts nothing, while no other process adds or removes a name of the file: each name has one lstat before its own
	unlink, so the first look of any set of a file's records saw those names and every other name not yet unlinked then
	(a name unlinked before it, a file named as an argument or a record still on its way, is one the set does not need),
	and the set meets the most seen only where no other name was left. (A name linked to the file from outside after its first unlink lets the
	later records meet the most seen with that name still there; a file made in the tree during the removal can take a
	removed file's inode and meet its entry.)"""
	# One int for the key and one for the value, not tuples: a file with several names can keep its entry for the whole call
	# (above; a million entries: 110 bytes each, 190 to 206 as tuples; Python 3.11 and 3.14, tracemalloc).
	tally = freed[1]
	for key, links, size in records:
		value = tally.get(key, 0)
		gone = (value & 0xFFFFFFFF) + 1
		most = max(value >> 32, links)
		if gone >= most:
			freed[0] += size
			tally.pop(key, None)
		else:
			tally[key] = (most << 32) | gone

class _HeldDirs:
	"""The directories on the path a removal walk or cursor (the copy's door, _dest_directory) is at, by descriptor, from a
	pinned root: one a level."""
	__slots__ = ('names', 'fds')

	def __init__(self, root_fd):
		self.names, self.fds = [None], [root_fd]

	def __len__(self):
		return len(self.fds)

	def top(self):
		return self.fds[-1]

	def push(self, name, fd):
		self.names.append(name)
		self.fds.append(fd)

	def pop(self):
		"""Leave the deepest directory (closed)."""
		os.close(self.fds.pop())
		self.names.pop()

	def truncate(self, depth):
		"""Leave the directories below the one at depth (0: the root)."""
		while len(self.fds) > depth + 1:
			self.pop()

	def close_all(self):
		for fd in self.fds:
			os.close(fd)
		self.names, self.fds = [], []

def _remove_listed_files(items, rmdir=False, rate_limiter=None, one_filesystem=False, progress=None, count_bytes=False):
	"""Worker body for remove_moved_sources, remove_extra_files and process_remove's -rwloff: unlink these (root, its identity, path below it)
	entries, files and links, in path order (with rmdir, remove_extra_dirs: rmdir them, non-empty ones kept). Never a directory: unlink refuses one, so a listed path that became a directory keeps what it
	holds; one already gone is no error. Each goes relative to its directory's descriptor, reached from the pinned root
	(_open_source_root) one component at a time with O_NOFOLLOW: a source root replaced, or a directory swapped for a
	symlink, in a tree other users can write to (this often runs as root) stops the removal instead of deleting outside
	the source. The descriptors of the current directory and of the ones above it stay open while the entries share
	them, so each directory is opened about once per job; nothing is stat'ed (a stat costs a server round trip on
	Lustre). rate_limiter (-F, in this process) paces the unlinks. With one_filesystem (-rme), a directory on another
	device than its root (a filesystem mounted below it that mountinfo did not list, a btrfs subvolume: as rsync -x) is
	not entered, with a note. progress (_RemoveProgress; a serial removal, in the parent): shown when it is due, checked
	once an entry, and given the counts at the end. Returns (bytes, seconds, files and links unlinked) as delete_file_bulk
	does (a remover of delete_file_list_parallel), bytes not counted; with count_bytes (process_remove's -rwloff jobs, an
	lstat before each unlink: _unlink_counted) a fourth and a fifth, the bytes of the entries whose last name went and the
	records of names of files that had others (for _tally_shared)."""
	start_time = time.monotonic()
	clock = time.monotonic
	# What this call removed, for progress: files and links unlinked, directories removed (one already gone counts, as in the walks).
	removed = folders = 0
	freed = [0] if count_bytes else None
	shared = [] if count_bytes else None
	def say(text):
		# A note of its own on stdout: the progress line, if open, ends first (_line).
		_line(text + '\n', sys.stdout)
	def remove(name, fd, path):
		nonlocal removed, folders
		try:
			if rmdir:
				os.rmdir(name, dir_fd=fd)
				folders += 1
			else:
				if rate_limiter is not None:
					_file_list_rate_limit(rate_limiter)
				if freed is None:
					os.unlink(name, dir_fd=fd)
				elif not _unlink_counted(name, fd, path, freed, shared):
					return
				removed += 1
		except FileNotFoundError:
			if rmdir:
				folders += 1
		except IsADirectoryError:
			pass
		except OSError as exc:
			if not rmdir:
				_unlink_failed(name, fd, path, exc)
			elif exc.errno in (errno.ENOTEMPTY, errno.EEXIST):
				say(f"Keeping non-empty directory: {path}")
			elif exc.errno == errno.EBUSY and _is_mount_point(path):
				# Mounted on since it was listed: another filesystem, left alone.
				say(f"Keeping mount point: {path}")
			else:
				_report_rmdir_failed(path, exc)
	fallback_devices = {}
	fallback_foreign = {}
	def foreign(root, rel):
		"""Without descriptors: a directory between root and rel is on another device than root (one_filesystem), as
		the descriptor cursor checks each one it opens. Each directory is looked at once."""
		try:
			if root not in fallback_devices:
				fallback_devices[root] = os.lstat(root).st_dev
			path = root
			for part in rel.split(os.sep)[:-1]:
				path = os.path.join(path, part)
				if path not in fallback_foreign:
					fallback_foreign[path] = os.lstat(path).st_dev != fallback_devices[root]
				if fallback_foreign[path]:
					return True
			return False
		except OSError:
			return False
	def remove_one(root, root_id, rel):
		nonlocal removed, folders
		if not rmdir:
			_file_list_rate_limit(rate_limiter)
			if _remove_one_listed(root, root_id, rel, freed, shared):
				removed += 1
			return
		e = _rmdir_below(root, root_id, rel)
		if e is None:
			folders += 1
			return
		path = root if rel in ('', '.') else os.path.join(root, rel)
		if e.errno in (errno.ENOTEMPTY, errno.EEXIST):
			say(f"Keeping non-empty directory: {path}")
		elif e.errno == errno.EBUSY and _is_mount_point(path):
			say(f"Keeping mount point: {path}")
		else:
			_report_rmdir_failed(path, e)
	if not _DIR_FD_WALK:
		try:
			for root, root_id, rel in items:
				# A serial removal's stop not acted on yet is, before the next entry goes (a no-op in a pool's worker).
				_check_stop()
				# Once an entry, before it goes: a slow unlink (a network filesystem) shows as soon as it returns.
				if progress is not None and clock() >= progress.due:
					progress.show(os.path.dirname(os.path.join(root, rel)), removed, folders)
				if one_filesystem and rel not in ('', '.') and foreign(root, rel):
					eprint(f'Other filesystem left: {os.path.dirname(os.path.join(root, rel))} is another filesystem below {root}: '
						'nothing in it is removed')
					continue
				remove_one(root, root_id, rel)
		finally:
			if progress is not None:
				progress.files += removed
				progress.folders += folders
		return (0, time.monotonic() - start_time, removed) + (() if freed is None else (freed[0], shared))
	# held: the directories down to the current one, from the root (_HeldDirs); None before the first root.
	held, current_root = None, None
	# (root, components) of a directory that could not be entered: nothing listed below it is removed.
	refused = None
	# The directory held shows (root, its path below the root): the next file in it needs no descriptor work.
	shown = None
	# With one_filesystem: the device of the current root.
	root_dev = None
	try:
		for root, root_id, rel in items:
			# A serial removal's stop not acted on yet is, before the next entry goes (a no-op in a pool's worker).
			_check_stop()
			if progress is not None and clock() >= progress.due:
				progress.show(os.path.dirname(os.path.join(root, rel)), removed, folders)
			if rel in ('', '.'):
				remove_one(root, root_id, rel)
				continue
			parent_rel, _, name = rel.rpartition(os.sep)
			if shown is not None and shown[0] == root and shown[1] == parent_rel:
				remove(name, held.top(), os.path.join(root, rel))
				continue
			shown = None
			parent = parent_rel.split(os.sep) if parent_rel else []
			if refused is not None and refused[0] == root and parent[:len(refused[1])] == refused[1]:
				continue
			if root != current_root:
				if held is not None:
					held.close_all()
					held = None
				current_root = None
				try:
					held = _HeldDirs(_open_source_root(root, root_id))
					if one_filesystem:
						root_dev = os.fstat(held.top()).st_dev
				except OSError as exc:
					if held is not None:
						held.close_all()
						held = None
					refused = (root, [])
					if not isinstance(exc, FileNotFoundError):
						_report_unremoved(root, exc)
					continue
				current_root = root
			depth = 0
			while depth < len(parent) and depth + 1 < len(held) and held.names[depth + 1] == parent[depth]:
				depth += 1
			held.truncate(depth)
			other_filesystem = False
			try:
				for part in parent[depth:]:
					fd = os.open(part, _BELOW_FLAGS, dir_fd=held.top())
					if one_filesystem:
						try:
							device = os.fstat(fd).st_dev
						except OSError:
							os.close(fd)
							raise
						if device != root_dev:
							# Another device below the root (one the listing did not see): not entered, closed now.
							os.close(fd)
							refused = (root, parent[:len(held)])
							eprint(f'Other filesystem left: {os.path.join(root, *refused[1])} is another filesystem below {root}: '
								'nothing in it is removed')
							other_filesystem = True
							break
					held.push(part, fd)
			except OSError as exc:
				refused = (root, parent[:len(held)])
				if not isinstance(exc, FileNotFoundError):
					_report_unremoved(os.path.join(root, *parent[:len(held)]), exc)
				continue
			if other_filesystem:
				continue
			shown = (root, parent_rel)
			remove(name, held.top(), os.path.join(root, rel))
	finally:
		if held is not None:
			held.close_all()
		if progress is not None:
			progress.files += removed
			progress.folders += folders
	return (0, time.monotonic() - start_time, removed) + (() if freed is None else (freed[0], shared))

_SCANDIR_FD = os.scandir in os.supports_fd
# Python 3.6 has no scandir on a descriptor. On Linux /proc/self/fd/N is the very directory descriptor N is open on (no
# lookup by path), and scandir of it reads d_type as scandir of N does.
_PROC_FD = not _SCANDIR_FD and os.path.isdir('/proc/self/fd')

def _scan_target(fd, path):
	"""What os.scandir reads directory descriptor fd (open on directory path) through: fd itself; else /proc/self/fd/N
	(Python 3.6 on Linux); else path while it still names the directory held (one stat; the descriptor, still held,
	keeps an automount there mounted), None when it no longer does (swapped since the open, for a symlink say)."""
	if _SCANDIR_FD:
		return fd
	if _PROC_FD:
		return '/proc/self/fd/%d' % fd
	try:
		held, named = os.fstat(fd), os.stat(path)
	except OSError:
		return None
	return path if (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino) else None

def _destination_roots(dests):
	"""{abspath(dest): (its real path, that path's _path_identity, dest's own identity)} for -rme: what lies below a
	destination is reached from its real path, as given (a symlink in it included: 'link/' is where the copy wrote) and
	then by descriptors. The destination itself, should it be extra, is the name as given: a symlink there is the link,
	never its target."""
	roots = {}
	for dest in dests:
		listed = os.path.abspath(dest)
		real = os.path.realpath(listed)
		roots[listed] = (real, _directory_identity(real), _path_identity(listed))
	return roots

def _checked_destination_roots(dests, pinned=None):
	"""_destination_roots now, checked against pinned (taken before the copy): a destination that resolves elsewhere
	now (swapped for a symlink, or a directory on its path), or that existed then and is another directory now, is
	reported and left out, so -rme does not clean it. One the copy created gets its identity now."""
	current = _destination_roots(dests)
	if pinned is None:
		return current
	checked = {}
	for listed, now in current.items():
		before = pinned.get(listed)
		if before is not None and (now[0] != before[0] or (before[1] is not None and now[1] != before[1])):
			eprint(f'Remove skipped: not removing extra entries from {listed}: it now leads to {now[0]}, not to the '
				f'destination the copy wrote ({before[0]})')
			continue
		checked[listed] = now
	return checked

def _items_below(pairs, roots, sort=True):
	"""[(root, its identity, path below it)] for pairs (path, the root it was listed below), for _remove_listed_files:
	roots maps each listed root (abspath) to (the root to remove from, its identity, the listed root's own identity).
	A relative path is taken from the CWD. The listed root itself is (listed root, its own identity, '.'): removed as
	the name given, never resolved. A path not below its root (it cannot be) is reported, not removed. With sort, in
	path order (neighbours share their directories' descriptors)."""
	items = []
	# Per listed root (a few): its absolute path, prefix and roots entry.
	known = {}
	# Paths compare natively; each root's entries stay together (they share its prefix).
	for path, listed_root in (sorted(pairs) if sort else pairs):
		root_info = known.get(listed_root)
		if root_info is None:
			absolute = os.path.abspath(listed_root)
			root_info = known[listed_root] = (absolute, absolute.rstrip(os.sep) + os.sep, roots[absolute])
		absolute, prefix, entry = root_info
		if not os.path.isabs(path):
			path = os.path.abspath(path)
		if path.startswith(prefix):
			items.append((entry[0], entry[1], path[len(prefix):]))
		elif path == absolute:
			items.append((absolute, entry[2], '.'))
		else:
			eprint(f'Remove process exception: not removing {path}: it is not below {absolute}')
	return items

def _new_rate_limiter():
	"""A _file_list_rate_limit state for -F (FILES_RATE_LIMIT) starting now, or None without -F."""
	return {'start_time': time.monotonic(), 'count': 0, 'limit': FILES_RATE_LIMIT} if FILES_RATE_LIMIT > 0 else None

class _RemoveProgress:
	"""The progress line of a removal, one object for it: plain -rm's descriptor walks (_remove_tree_fd) and its -pfl jobs
	(_remove_trees_parallel); a move's and -rme's serial removal (_remove_listed_files) and a move's pass over its source
	directories. They show it when it is due, every _LINE_INTERVAL seconds while they work, at a terminal and through a
	pipe, in the style of the listing's (get_file_list_serial, which 9.73's -rm removed through): the current directory's last
	50 characters, then 'Removed: N Folders: M' (N entries unlinked, M directories removed), with '| Overall: N Files' under
	-F (plain -rm's). The walks check due once an entry, so a wide directory shows as it goes, and a slow unlink (a network
	filesystem) as soon as it returns. The line is left open, for the next frame to start over (_BAR_DRAWN; _end_line ends
	it). Walks add what they removed when they end (files, folders)."""
	__slots__ = ('start', 'due', 'files', 'folders', 'rate_limiter', 'overall_before')

	def __init__(self, rate_limiter=None):
		self.start = time.monotonic()
		self.due = self.start + _LINE_INTERVAL
		self.files = self.folders = self.overall_before = 0
		self.rate_limiter = rate_limiter

	def show(self, path, files=0, folders=0):
		"""Draw a frame for path, the directory being worked in. files and folders: what the running walk has removed so far,
		on top of what the walks before it removed."""
		global _BAR_DRAWN
		now = time.monotonic()
		self.due = now + _LINE_INTERVAL
		files += self.files
		folders += self.folders
		suffix = ''
		if files:
			suffix += f'Removed: {format_bytes(files,use_1024_bytes=False,to_str=True)} '
		if folders:
			suffix += f'Folders: {format_bytes(folders,use_1024_bytes=False,to_str=True)} '
		if self.rate_limiter:
			suffix += f'| Overall: {format_bytes(self.rate_limiter["count"] + self.overall_before,use_1024_bytes=False,to_str=True)} Files'
		# Marked before the draw: a stop that raises inside it (after the frame is written, as the test's does) leaves a line the
		# next writer ends. Marked after, the stop's report would land on the frame (3.6 under a CPU quota: 1 run of 30).
		_BAR_DRAWN = True
		multiCMD.print_progress_bar(iteration=int(now - self.start), total=0, prefix=path[-50:], suffix=suffix)

def _remove_items(items, single_thread=False, max_workers=1, verbose=False, files_per_job=1, one_filesystem=False, progress=None,
		report=True, freed=None):
	"""Unlink items (see _remove_listed_files) in this process, paced by -F, or in pool jobs of neighbouring entries,
	large enough to share their directories' descriptors (with -F as given, as delete_file_list_parallel paces by
	job). With one_filesystem (-rme) nothing on another filesystem than its root is removed. progress (_RemoveProgress):
	the line in this process (the pool's jobs show the "Deleted" bar instead). report: see delete_file_list_parallel
	(-rwloff: the walk after the jobs reports). freed (process_remove's count_bytes, for -rwloff): gains the bytes the
	unlinks freed, through its tally (_tally_shared) for files with other names. Returns the number of files and links
	unlinked (not the ones that could not be; a pool job that died part way counts none, its unlinks left out, and none of
	its bytes)."""
	if not items:
		return 0
	collect = None
	if freed is not None:
		def collect(counted, records):
			freed[0] += counted
			_tally_shared(freed, records)
	if single_thread or max_workers <= 1:
		result = _remove_listed_files(items, rate_limiter=_new_rate_limiter(), one_filesystem=one_filesystem, progress=progress,
			count_bytes=freed is not None)
		if collect is not None:
			collect(*result[3:])
	else:
		job_size = files_per_job if FILES_RATE_LIMIT > 0 else max(files_per_job, min(256, len(items) // (max_workers * 4) or 1))
		remover = functools.partial(_remove_listed_files, one_filesystem=True) if one_filesystem else _remove_listed_files
		if freed is not None:
			remover = functools.partial(remover, count_bytes=True)
		result = delete_file_list_parallel(items, max_workers, verbose, job_size, remover=remover, report=report, collect=collect)
	return result[2]

def _dir_entries(fd, progress=None, path=None, files=0, folders=0):
	"""[(name, is a directory)] for directory descriptor fd, a symlink being no directory: from d_type where scandir can
	read the descriptor (_scan_target; no stat per entry, a server round trip each on Lustre), else listdir and a stat
	each. None: unknown (no d_type, and its stat failed). progress (_RemoveProgress, the walk's): shown for path when it is
	due, checked once an entry, with the walk's counts so far (files, folders): a directory whose listing alone takes over
	_LINE_INTERVAL seconds (millions of entries, a slow network filesystem) shows as it is listed."""
	result = []
	clock = time.monotonic
	due = progress.due if progress is not None else None
	if _SCANDIR_FD or _PROC_FD:
		with os.scandir(_scan_target(fd, None)) as entries:
			for entry in entries:
				if due is not None and clock() >= due:
					progress.show(path, files, folders)
					due = progress.due
				try:
					result.append((entry.name, entry.is_dir(follow_symlinks=False)))
				except OSError:
					# Unknown (no d_type, and its stat failed): None; the walk tries it as a directory first.
					result.append((entry.name, None))
		return result
	for name in os.listdir(fd):
		if due is not None and clock() >= due:
			progress.show(path, files, folders)
			due = progress.due
		try:
			result.append((name, stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode)))
		except FileNotFoundError:
			continue
		except OSError:
			result.append((name, None))
	return result

def _is_directory_now(name, dir_fd, exc):
	"""True when an unlink of name failed because it is a directory (EISDIR; macOS says EPERM)."""
	if isinstance(exc, IsADirectoryError):
		return True
	if isinstance(exc, PermissionError):
		try:
			return stat.S_ISDIR(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode)
		except OSError:
			return False
	return False

def _changed(fd, expected):
	"""fd, when it is the directory expected (an lstat) was taken of; else closed, and OSError ESTALE."""
	try:
		st = os.fstat(fd)
		if (st.st_dev, st.st_ino) == (expected.st_dev, expected.st_ino):
			return fd
		raise OSError(errno.ESTALE, 'changed while being removed; not entered')
	except BaseException:
		os.close(fd)
		raise

def _remove_tree_fd(root, root_id, exclude=None, remove_files=False, rate_limiter=None, spelled=None, parent_fd=None,
		mounts=None, progress=None, freed=None):
	"""Walk the directory tree at root by descriptors from the pinned root (_open_source_root), each directory opened
	relative to its parent with O_NOFOLLOW, deepest first, as shutil.rmtree does (one open and one listing per directory):
	rmdir each directory once its entries are handled. With remove_files (plain -rm) its other entries are unlinked
	first; without (a move's second pass) they are left. Excluded paths are not entered or removed. Returns (entries
	unlinked, entries left in place, excluded ones aside; errors as (path, OSError)): a directory swapped for a symlink,
	or a root replaced, is an error and nothing below it is touched. A directory that still holds something stays.
	rate_limiter (a _file_list_rate_limit state, -F) paces the unlinks. spelled: root as the caller wrote it, the base of
	the paths excludes are matched against (and errors name). progress (_RemoveProgress, plain -rm): shows the removal as it
	goes, and is given its counts when the walk ends. freed (process_remove's count_bytes): gains what the unlinks free
	(_unlink_counted).

	For the apply's forced removal (_remove_tree_around_mounts): parent_fd, a descriptor of root's parent, starts the
	walk there instead of at the pinned root: root is its entry basename(root), opened with O_NOFOLLOW, checked against
	root_id (a stat_result), and removed relative to it. mounts: (mount points, device): an entry that is a mount point
	(of any type) or a directory on another device is left in place, in left, with the directories above it. Each entry
	is then stat'ed, each directory checked against that stat once opened, and a directory whose listing fails is still
	tried with rmdir.

	A root of a plain -rm that still holds something, with nothing excluded in it and no error said, is an error itself, as rm's
	(files written meanwhile; what NFS keeps of an open file)."""
	removed, left, errors = 0, [], []
	kept = False
	folders = 0
	clock = time.monotonic
	if not _DIR_FD_WALK:
		base = spelled if spelled is not None else root
		directories = []
		def tick(dirpath):
			# While a directory is listed, as the descriptor walk's listing does (_dir_entries).
			if clock() >= progress.due:
				progress.show(dirpath, removed, folders)
		for dirpath, dirnames, filenames in _walk(base, tick=tick if progress is not None else None):
			directories.append(dirpath)
			# os.walk lists a symlink to a directory among the directories: it is a link, removed like a file.
			links = [name for name in dirnames if os.path.islink(os.path.join(dirpath, name))]
			for name in filenames + links:
				path = os.path.join(dirpath, name)
				if exclude and is_excluded(path, exclude):
					continue
				if not remove_files:
					left.append(path)
				else:
					_file_list_rate_limit(rate_limiter)
					if _remove_one_listed(root, root_id, os.path.relpath(path, base), freed):
						removed += 1
					if progress is not None and clock() >= progress.due:
						progress.show(dirpath, removed, folders)
			dirnames[:] = [name for name in dirnames if name not in links and not (exclude and is_excluded(os.path.join(dirpath, name), exclude, True))]
		for directory in sorted(directories, key=lambda path: path.count(os.sep), reverse=True):
			e = _rmdir_below(root, root_id, os.path.relpath(directory, base))
			if e is None:
				folders += 1
			elif e.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.EBUSY):
				errors.append((directory, e))
			if progress is not None and clock() >= progress.due:
				progress.show(directory, removed, folders)
		if progress is not None:
			progress.files += removed
			progress.folders += folders
		return removed, left, errors
	try:
		if parent_fd is None:
			root_fd = _open_source_root(root, root_id)
		else:
			root_fd = _changed(os.open(os.path.basename(root), _BELOW_FLAGS, dir_fd=parent_fd), root_id)
	except FileNotFoundError:
		return removed, left, errors
	except OSError as e:
		return removed, left, [(root, e)]
	held = _HeldDirs(root_fd)
	# frames: [path, subdirectory names, next one, name in the parent], one per directory held (the root first)
	frames = []
	def enter(fd, path, name):
		"""Handle the entries of directory fd (just opened, or the root's), then hold it (frames, held)."""
		nonlocal removed, kept
		try:
			entries = _dir_entries(fd, progress, path, removed, folders) if mounts is None else [(entry, None) for entry in os.listdir(fd)]
		except OSError as e:
			errors.append((path, e))
			if mounts is None:
				if name is not None:
					os.close(fd)
				return False
			entries = []
		subdirectories = []
		for entry, is_dir in entries:
			child = os.path.join(path, entry)
			if exclude and is_excluded(child, exclude, is_dir is not False):
				kept = True
				continue
			if mounts is not None:
				try:
					info = os.stat(entry, dir_fd=fd, follow_symlinks=False)
				except FileNotFoundError:
					continue
				except OSError as e:
					errors.append((child, e))
					continue
				if child in mounts[0] or (stat.S_ISDIR(info.st_mode) and info.st_dev != mounts[1]):
					left.append(child)
				elif stat.S_ISDIR(info.st_mode):
					subdirectories.append((entry, False, info))
				else:
					try:
						os.unlink(entry, dir_fd=fd)
						removed += 1
					except FileNotFoundError:
						pass
					except OSError as e:
						errors.append((child, e))
				continue
			if is_dir is None:
				# Unknown: tried as a directory first (its open says ENOTDIR / ELOOP if it is none).
				subdirectories.append((entry, True, None))
			elif is_dir:
				subdirectories.append((entry, False, None))
			elif not remove_files:
				left.append(child)
			else:
				if rate_limiter is not None:
					_file_list_rate_limit(rate_limiter)
				try:
					if freed is None:
						os.unlink(entry, dir_fd=fd)
					else:
						_unlink_counted(entry, fd, child, freed)
					removed += 1
				except FileNotFoundError:
					pass
				except OSError as e:
					if _is_directory_now(entry, fd, e):
						# A directory now (it changed since it was read): removed as one.
						subdirectories.append((entry, False, None))
					else:
						errors.append((child, e))
				# Once an entry: a wide directory, or a slow unlink, shows as it goes (a clock read is nothing to an unlink).
				if progress is not None and clock() >= progress.due:
					progress.show(path, removed, folders)
		if name is not None:
			held.push(name, fd)
		frames.append([path, subdirectories, 0, name])
		return True
	busy = (errno.ENOTEMPTY, errno.EEXIST) if remove_files else (errno.ENOTEMPTY, errno.EEXIST, errno.EBUSY)
	try:
		if not enter(held.top(), spelled if spelled is not None else root, None):
			return removed, left, errors
		while frames:
			frame = frames[-1]
			# A directory at a time: a tree of directories with nothing in them shows too.
			if progress is not None and clock() >= progress.due:
				progress.show(frame[0], removed, folders)
			if frame[2] < len(frame[1]):
				entry, unknown, expected = frame[1][frame[2]]
				frame[2] += 1
				try:
					fd = os.open(entry, _BELOW_FLAGS, dir_fd=held.top())
					if expected is not None:
						fd = _changed(fd, expected)
				except FileNotFoundError:
					continue
				except OSError as e:
					child = os.path.join(frame[0], entry)
					if not (unknown and e.errno in (errno.ENOTDIR, errno.ELOOP)):
						errors.append((child, e))
					elif not remove_files:
						left.append(child)
					else:
						# No directory after all (a file or a symlink): unlinked.
						_file_list_rate_limit(rate_limiter)
						try:
							if freed is None:
								os.unlink(entry, dir_fd=held.top())
							else:
								_unlink_counted(entry, held.top(), child, freed)
							removed += 1
						except FileNotFoundError:
							pass
						except OSError as unlink_error:
							errors.append((child, unlink_error))
					continue
				enter(fd, os.path.join(frame[0], entry), entry)
				continue
			frames.pop()
			if not frames:
				if parent_fd is None:
					e = _rmdir_below(root, root_id, '.')
				else:
					try:
						os.rmdir(os.path.basename(root), dir_fd=parent_fd)
						e = None
					except FileNotFoundError:
						e = None
					except OSError as rmdir_error:
						e = rmdir_error
				if e is None:
					folders += 1
				elif e.errno not in busy or remove_files and parent_fd is None and not (kept or errors):
					errors.append((root, e))
				break
			held.pop()
			try:
				os.rmdir(frame[3], dir_fd=held.top())
				folders += 1
			except FileNotFoundError:
				# Already gone: counted as every other walk does (_rmdir_below gives None for it).
				folders += 1
			except OSError as e:
				if e.errno not in busy:
					errors.append((frame[0], e))
	finally:
		held.close_all()
		if progress is not None:
			progress.files += removed
			progress.folders += folders
	return removed, left, errors

# (shared count or None, start time, files per second or 0, live counts) in a -rm -pfl pool's workers (_init_rate_share)
_RATE_SHARE = None

def _init_rate_share(counter, start_time, limit, live=None):
	"""Pool initializer for -rm -pfl: under -F the jobs take their unlink slots from one shared counter; live: a count for
	each worker of what it has unlinked (_remove_directory_entries), which the parent's progress line shows."""
	global _RATE_SHARE
	_RATE_SHARE = (counter, start_time, limit, live)

def _shared_clock():
	"""Seconds on a clock every process of the host reads alike. time.monotonic() is not one on macOS with Python 3.7 to 3.9:
	it counts from the interpreter's start (CPython's per-process t0), so a spawned pool worker's reads its own age."""
	if hasattr(time, 'clock_gettime') and hasattr(time, 'CLOCK_MONOTONIC'):
		return time.clock_gettime(time.CLOCK_MONOTONIC)
	return time.monotonic()

def _shared_rate_wait():
	"""-F across pool jobs: take the next slot of the shared count and sleep until its time (a no-op without -F)."""
	if _RATE_SHARE is None or not _RATE_SHARE[2]:
		return
	counter, start_time, limit = _RATE_SHARE[:3]
	with counter.get_lock():
		counter.value += 1
		slot = counter.value
	wait = slot / limit - (_shared_clock() - start_time)
	if wait > 0:
		time.sleep(wait)

def _remove_directory_entries(path, expected_id, exclude=None, count_bytes=False):
	"""Worker body for the parallel plain -rm (-pfl): unlink the entries of directory path that are no directories,
	relative to its descriptor, and return (entries unlinked, [(subdirectory path, its identity)]) for the caller to
	queue, and with count_bytes (process_remove's: an lstat before each unlink, _unlink_counted) a third and a fourth, the
	bytes of the entries whose last name went and the records of names of files that had others (for _tally_shared). Each
	unlink takes its -F slot first (_shared_rate_wait), before the lstat. path is opened with O_NOFOLLOW and must still be
	expected_id, what its parent's listing (or the root's pin) saw: reached through a directory swapped for a symlink it is
	another directory, refused and reported."""
	freed = [0] if count_bytes else None
	shared = [] if count_bytes else None
	nothing = (0, []) if freed is None else (0, [], 0, [])
	try:
		fd = os.open(path, _BELOW_FLAGS)
	except FileNotFoundError:
		return nothing
	except OSError as exc:
		# Too deep to open by path: left to _remove_tree_fd, which reaches it relative to its parent.
		if exc.errno != errno.ENAMETOOLONG:
			_report_unremoved(path, exc)
		return nothing
	removed, subdirectories = 0, []
	# This worker's live count (its first cell in the pool's, _my_live): it alone writes it, so it needs no lock. A wide directory
	# shows on the parent's line as it is emptied: what this job unlinked goes in every _LINE_INTERVAL seconds (one clock read an
	# unlink: nothing to an unlink, measured), and the rest before it returns.
	live, cell = _my_live()
	clock = time.monotonic
	published, publish_at = 0, clock() + _LINE_INTERVAL
	try:
		st = os.fstat(fd)
		if expected_id is None or (st.st_dev, st.st_ino) != tuple(expected_id):
			_report_unremoved(path, _replaced(path))
			return nothing
		for name, is_dir in _dir_entries(fd):
			child = os.path.join(path, name)
			if exclude and is_excluded(child, exclude, is_dir is not False):
				continue
			if is_dir or is_dir is None:
				try:
					child_st = os.stat(name, dir_fd=fd, follow_symlinks=False)
				except FileNotFoundError:
					continue
				except OSError as exc:
					_report_unremoved(child, exc)
					continue
				if stat.S_ISDIR(child_st.st_mode):
					subdirectories.append((child, (child_st.st_dev, child_st.st_ino)))
					continue
				if is_dir:
					continue
			try:
				_shared_rate_wait()
				if freed is None:
					os.unlink(name, dir_fd=fd)
				elif not _unlink_counted(name, fd, child, freed, shared):
					continue
				removed += 1
				if live is not None and clock() >= publish_at:
					live[cell] += removed - published
					published, publish_at = removed, clock() + _LINE_INTERVAL
			except FileNotFoundError:
				pass
			except OSError as exc:
				if not _is_directory_now(name, fd, exc):
					_report_unremoved(child, exc)
					continue
				# A directory now: queued like the others.
				try:
					child_st = os.stat(name, dir_fd=fd, follow_symlinks=False)
				except OSError:
					continue
				subdirectories.append((child, (child_st.st_dev, child_st.st_ino)))
	except OSError as exc:
		_report_unremoved(path, exc)
	finally:
		os.close(fd)
	if live is not None:
		live[cell] += removed - published
	return (removed, subdirectories) + (() if freed is None else (freed[0], shared))

def _remove_trees_parallel(trees, max_workers, exclude=None, rate_limiter=None, progress=None, freed=None):
	"""-pfl: empty the directories of trees ([(root, its identity)]) in pool jobs, one directory each
	(_remove_directory_entries), queueing the subdirectories each job reports. What a job could not remove is left for the
	walk after them (_remove_tree_fd), which meets it again and reports it: the jobs' error lines are left out. With rate_limiter (-F), the jobs pace
	each unlink from one shared count (_shared_rate_wait), and the count carries on into the walk after. progress
	(_RemoveProgress): the loop shows it when it is due, for the directory the oldest running job empties, with what the workers
	have unlinked so far (their live counts: a job on a wide directory counts as it goes), and is given the jobs' count at the end.
	freed (process_remove's count_bytes): gains the bytes the jobs' unlinks freed, through its tally (_tally_shared) for files
	with other names (a job that crashed: none of them). Returns the entries unlinked; the directories themselves are left
	for _remove_tree_fd."""
	queue = deque(trees)
	futures = {}
	removed = 0
	share = None
	current = trees[0][0] if trees else ''
	# What each worker has unlinked so far, its jobs' running counts included (_remove_directory_entries): the line's count.
	live = _new_live(max_workers) if progress is not None else None
	if rate_limiter:
		# Every job paces each unlink from one shared count (a wide directory too, not just the queueing of jobs), which each
		# worker gets from the pool's initializer (Python 3.6's: hpcp's own, _initializer_36; a forked worker inherits it).
		counter = multiprocessing.Value('d', rate_limiter['count'])
		# The start on a clock every process reads alike (_shared_clock), not this process's time.monotonic(): on macOS with
		# Python 3.7 to 3.9 a spawned worker's counts from its own start, and each unlink waited about the parent's age.
		share = (counter, _shared_clock() - (time.monotonic() - rate_limiter['start_time']), rate_limiter['limit'], live)
	elif live is not None:
		share = (None, 0, 0, live)
	with _pool(max_workers, rate=share) as executor:
		while queue or futures:
			while queue and len(futures) < max_workers * 2:
				path, identity = queue.popleft()
				futures[_submit_task(executor, _remove_directory_entries, path, identity, exclude, freed is not None)] = path
			# Until a frame is due (a job on a wide directory reports when it is done, the line shows meanwhile); a frame already
			# due waits for nothing (0 returns at once, and the frame below moves the due time on).
			timeout = 1 if progress is None else min(1, max(0, progress.due - time.monotonic()))
			for future in _wait(futures, executor, timeout):
				futures.pop(future)
				# What a job could not remove the walk after the jobs meets again, and reports once (9.95 reported it twice).
				count, subdirectories, *counted = _task_result(future, (0, []), 'Remove process exception', report=False)
				removed += count
				queue.extend(subdirectories)
				if counted:
					freed[0] += counted[0]
					_tally_shared(freed, counted[1])
			if progress is not None and time.monotonic() >= progress.due:
				if rate_limiter:
					rate_limiter['count'] = counter.value
				# The folder the oldest running job empties, with what the workers have unlinked so far (a worker without a slot
				# publishes nothing, and where no live counts could be made the jobs' reports are all there is).
				current = next(iter(futures.values()), current)
				progress.show(current, removed if live is None else max(removed, _live_sum(live)))
	if rate_limiter:
		rate_limiter['count'] = counter.value
	if progress is not None:
		progress.files += removed
	return removed

def _rmdir_below(root, root_id, rel):
	"""rmdir root/rel relative to its parent's descriptor (_parent_below). Returns the OSError, or None when it is gone."""
	fd = None
	# 'root/.' cannot be removed by path (EINVAL): the root itself is root.
	path = root if rel in ('', '.') else os.path.join(root, rel)
	try:
		fd, name, identity = _parent_below(root, root_id, rel)
		if identity is not None:
			st = os.stat(name, dir_fd=fd, follow_symlinks=False) if fd is not None else os.lstat(path)
			if (st.st_dev, st.st_ino) != tuple(identity):
				raise _replaced(root)
		if fd is not None:
			os.rmdir(name, dir_fd=fd)
		else:
			os.rmdir(path)
	except FileNotFoundError:
		return None
	except OSError as e:
		return e
	finally:
		if fd is not None:
			os.close(fd)
	return None

def _same_contents(first, second, second_open=None, first_open=None):
	"""True when two regular files hold the same bytes, read to the end; an OSError is the caller's. first_open, second_open:
	callables that open them unbuffered (is_file_identical's src_open, dest_open)."""
	with (open(first, 'rb') if first_open is None else io.BufferedReader(first_open())) as one, (
			open(second, 'rb') if second_open is None else io.BufferedReader(second_open())) as other:
		while True:
			chunk = one.read(1 << 20)
			if chunk != other.read(1 << 20):
				return False
			if not chunk:
				return True

# Filesystems where a stat by name is a round trip to a server for each part of the path the client checks again: there
# the copy check looks at a directory's landings relative to it, opened once (_lstat_below: one path walk a directory, not
# one a landing). Measured on Linux NFS (an EL8 v4.1 loopback mounted actimeo=0, a rerun's copy check of 100,000 landings
# in 10,000 directories: 2.4 times fewer GETATTRs, 2 to 2.4 times faster), and on macOS (26.6.2, the 9.97 design check:
# the same server calls either way with default options, but by directory 2.3 to 3.0 times faster on an SMB mount with
# 10,000 directories of one file each, 3 times on NFSv3 noac with 50 directories of 1,000 files, 12% slower on NFSv3 noac
# with 10,000 directories of one file (8.25 s by path, 9.20 s by directory, one pair), and at most 0.17 s slower for 10,000
# directories where all is cached; macOS names the two smbfs and nfs). The others are listed because their
# clients ask the server along a path walk in the same way, not measured. On a local filesystem the opens cost more than
# the path walks they save (about 10 to 25% slower, Docker; 2.3 times on a macOS APFS, each open and close about 20 us), so
# there a landing is looked at by its path, as in 9.86.
_NETWORK_FS = frozenset(('nfs', 'nfs4', 'lustre', 'gpfs', 'cifs', 'smb3', 'smbfs', 'ceph', 'beegfs'))

def _on_network_fs(paths):
	"""True when one of paths (the destinations) is on a _NETWORK_FS: one look a destination, its type from the mount table
	(_mount_type, Linux) or from statfs (_statfs_type, macOS: 22 us on APFS, one round trip on a network mount); elsewhere
	never, and a destination that cannot be asked is not."""
	for path in paths:
		try:
			if (_statfs_type(path) if sys.platform == 'darwin' else _mount_type(os.stat(path).st_dev)) in _NETWORK_FS:
				return True
		except (OSError, ImportError):
			pass
	return False

# A landing directory opened to look at the names in it (_lstat_below): on Linux by O_PATH, which needs no read permission.
_LOOK_DIRECTORY_FLAGS = getattr(os, 'O_PATH', os.O_RDONLY) | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_CLOEXEC', 0)

class _OpenedDirectories(dict):
	"""{directory: its descriptor, None where it is not there, False where it is asked by path}: the landing directories one
	chunk of the copy check opened (_lstat_below), closed at the chunk's end."""
	def __enter__(self):
		return self
	def __exit__(self, *exc):
		for fd in self.values():
			if type(fd) is int:
				os.close(fd)

def _lstat_below(path, opened):
	"""os.lstat(path), relative to its directory opened once for all the names in it (opened: _OpenedDirectories): one path
	walk a directory, not one a name. The same answer: the kernel resolves the directory as the path walk does (a link to it
	followed, an 8.3 alias of the name found), and a directory that is not there has no names. One that cannot be opened for
	this (another error) is asked by path."""
	directory, name = os.path.split(path)
	if not name:
		return os.lstat(path)
	if directory not in opened:
		try:
			opened[directory] = os.open(directory, _LOOK_DIRECTORY_FLAGS)
		except OSError as e:
			opened[directory] = None if e.errno in (errno.ENOENT, errno.ENOTDIR) else False
	fd = opened[directory]
	if fd is None:
		raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
	if fd is False or os.stat not in os.supports_dir_fd:
		return os.lstat(path)
	return os.lstat(name, dir_fd=fd)

def _not_held(entries, src_paths, dests, dest_image=False, max_workers=1, move=True):
	"""The files and links of a copy (entries: absolute source paths) that no landing holds, as {path: why}: a move keeps
	them. A backstop that needs no rule on names: whatever the destination took for one name (an 8.3 alias, a legacy
	charset's other case, names of different lengths), one source's landing then holds another's content, or is one
	file with another source's landing, or is the source itself.

	move=False, the end of a copy that removes nothing: only a landing that is one file with another source's landing
	is reported, the clash itself, as both of its sources' lines, and a source that is at none of its landings. A landing
	of the source's own file is held, and one that differs from a source changed during the copy is what cp copied:
	neither is a clash, and nothing is read.

	A landing (each source above an entry gives one in each destination, as -rme's expected paths) holds its source when
	it is there and of its kind (a file's landing that is a symlink the operator named with -d is what it leads to: the copy
	wrote through it; one below a destination is no landing of a file, as the copy replaces it); a
	regular file's of its size and, unless -co, of its modification time (_one_time, as the skip check) or else of its
	contents; not the source itself (one inode, unless the source has other names that keep it, and never through a
	symlink); and, where the two share a directory as spelled and only their numbers differ (exFAT through FUSE gives each
	spelling a number of its own), the directory is asked by making both names (_ask_names). A landing that is one file
	with the landing of another source (another file) holds neither: both stay, whatever the content each now shows. One
	lstat of each source and each landing (a copy: of each landing), in max_workers threads where a stat waits; a file is
	read only when its landing's time disagrees. Where a destination is on a network filesystem (_NETWORK_FS), the entries go
	by source directory and each landing is lstat'ed relative to its directory, opened once a chunk (_lstat_below); elsewhere
	by its path. Where two landings may be one file, only the entries whose fingerprint met another's are looked at again.
	Memory: entries as a list, 16 bytes for each landing (and 8 for each entry, its place by directory, when grouped), and
	records only for what is reported or asked; the stats are dropped once looked at."""
	by_source = _by_source(_src_to_dest_map(src_paths, dests, dest_image))
	# A file's landings are its directory's, with its name: each directory is mapped once (a source itself goes by _landings).
	in_directory = {}
	def landings_of(path):
		if path in by_source:
			return list(dict.fromkeys(_landings(path, by_source)))
		parent, name = os.path.split(path)
		if parent not in in_directory:
			in_directory[parent] = list(dict.fromkeys(_landings(parent, by_source)))
		return [os.path.join(landing, name) for landing in in_directory[parent]]
	def judge(path, st, landing, lt, through_link):
		# Why landing does not hold path, or None when it does (the directory may still be asked, below).
		if (lt.st_dev, lt.st_ino) == (st.st_dev, st.st_ino):
			if landing == path or st.st_nlink < 2 or through_link:
				return f'{landing} is the source itself'
			return None
		if stat.S_IFMT(lt.st_mode) != stat.S_IFMT(st.st_mode):
			return f'{landing} is another kind of entry'
		if (stat.S_ISCHR(st.st_mode) or stat.S_ISBLK(st.st_mode)) and lt.st_rdev != st.st_rdev:
			return f'{landing} is another device'
		if not stat.S_ISREG(st.st_mode):
			return None
		if lt.st_size != st.st_size:
			return f'{landing} holds other content ({lt.st_size} bytes, not {st.st_size})'
		if CONTENT_ONLY or _one_time(st.st_mtime_ns, lt.st_mtime_ns, landing, lt.st_dev):
			return None
		# A time the landing could not keep is no proof of other content: vfat keeps none before 1980 (it sets
		# 315532800), so such a file's landing is read against it; a read only where the time disagrees. (One a second or two off can
		# be a source's that was written anew since its copy.)
		try:
			if _same_contents(path, landing):
				return None
		except OSError as e:
			return f'{landing} could not be compared with it ({e.strerror})'
		return f'{landing} holds other content (modified at another time)'
	def source_stat(path):
		try:
			return os.lstat(path)
		except OSError:
			return None
	def landed(path, st, lstat):
		"""(the source's lstat or None, [(landing, its stat, written through a link)] for each landing there). lstat: os.lstat,
		or _lstat_below with the chunk's opened directories."""
		found = []
		for landing in landings_of(path):
			try:
				lt = lstat(landing)
			except OSError:
				continue
			if stat.S_ISLNK(lt.st_mode) and st is None:
				# A copy asks the source only beside a link at its landing, or where two sources may share a landing (below).
				st = source_stat(path)
				if st is None:
					return None, []
			# Only a link the operator named (-d) is written through, as cp follows its destination; one below a destination
			# was replaced by the copy (_cp_once), so a link there now is not what it wrote.
			through_link = stat.S_ISLNK(lt.st_mode) and not stat.S_ISLNK(st.st_mode) and os.path.abspath(landing) in NAMED_DESTS
			if through_link:
				try:
					lt = os.stat(landing)
				except OSError:
					# A link that leads nowhere holds nothing.
					through_link = False
			found.append((landing, lt, through_link))
		return st, found
	# A landing file with other names was not written by this run (the copy replaces a file with other names by a new one,
	# _cp_once): it was there, and held the source already (a destination deduplicated by hard links). Any other landing file is fingerprinted, (st_dev, st_ino) hashed, to find two that may be one file.
	def look(chunk):
		"""(the fingerprints of chunk's landing files with the position of each one's entry, {path: why} not held, {directory:
		[(path, landing)]} to ask, and {path: its held landings} for those asked about)."""
		prints, owners, not_held, ask, held = array.array('q'), array.array('q'), {}, {}, {}
		with _OpenedDirectories() as opened:
			lstat = functools.partial(_lstat_below, opened=opened) if grouped else os.lstat
			for position in chunk:
				path = entries[position]
				st = source_stat(path) if move else None
				if move and st is None:
					# Gone already: the removal has nothing to take.
					continue
				st, found = landed(path, st, lstat)
				for _, lt, _ in found:
					if lt.st_nlink < 2:
						prints.append(hash((lt.st_dev, lt.st_ino)))
						owners.append(position)
				if not move:
					# A copy whose landing is not there, though its source still is: lost (on vfat, beside an 8.3 alias of its
					# name). A copy that failed has said so, and hpcp() leaves these out for its sources.
					if not found and (st or source_stat(path)):
						not_held[path] = f'it is at none of its landings ({", ".join(landings_of(path))})'
					continue
				why, mine, pairs = None, [], []
				for landing, lt, through_link in found:
					reason = judge(path, st, landing, lt, through_link)
					if reason:
						why = why or reason
						continue
					if os.path.dirname(landing) == os.path.dirname(path) and (lt.st_dev, lt.st_ino) != (st.st_dev, st.st_ino):
						pairs.append((path, landing))
					mine.append(landing)
				if not mine:
					not_held[path] = why or f'it is at none of its landings ({", ".join(landings_of(path))})'
				elif pairs:
					ask.setdefault(os.path.dirname(path), []).extend(pairs)
					held[path] = mine
		return prints, owners, not_held, ask, held
	entries = entries if isinstance(entries, list) else list(entries)
	grouped = _on_network_fs(dests)
	if grouped:
		# The entries by source directory (a source directory's files share their landing directories, each opened once a
		# chunk), as their positions.
		by_directory = {}
		for index, path in enumerate(entries):
			by_directory.setdefault(path.rpartition(os.sep)[0], []).append(index)
		order = array.array('q', itertools.chain.from_iterable(by_directory.values()))
		del by_directory
	else:
		order = range(len(entries))
	def chunks(positions):
		# 1024 entries a chunk: _looked_at's thread handoff
		it = iter(positions)
		return iter(lambda: list(itertools.islice(it, 1024)), [])
	prints, owners, not_held, ask, held = array.array('q'), array.array('q'), {}, {}, {}
	for part_prints, part_owners, part_not_held, part_ask, part_held in _looked_at(chunks(order), look, max_workers):
		prints.extend(part_prints)
		owners.extend(part_owners)
		not_held.update(part_not_held)
		for directory, pairs in part_ask.items():
			ask.setdefault(directory, []).extend(pairs)
		held.update(part_held)
	# A move in one directory under another name: are the two one name there? Each directory once, about all its names.
	for directory, pairs in ask.items():
		answers, unknown = _ask_names(directory, list(dict.fromkeys(os.path.basename(name) for pair in pairs for name in pair)))
		for path, landing in pairs:
			mine, theirs = os.path.basename(path), os.path.basename(landing)
			if mine in unknown or theirs in unknown or answers.get(mine) == answers.get(theirs):
				held[path] = [other for other in held.get(path, ()) if other != landing]
				reason = unknown.get(mine) or unknown.get(theirs)
				why = f'{landing} may be the source itself, and the directory cannot be asked: {reason}' if reason else f'{landing} is the source itself, under another spelling'
				if not held[path]:
					not_held[path] = why
	# Two sources (two files) at one landing file, whatever it holds now: the destination took their names for one, and
	# one of the contents is not there. Fingerprints met twice are looked at again, for those landings only.
	shared, previous = set(), None
	for fingerprint in sorted(prints):
		if fingerprint == previous:
			shared.add(fingerprint)
		previous = fingerprint
	if not shared:
		return not_held
	# Only the entries whose fingerprint met another's are looked at again (by their positions).
	again = sorted({owners[k] for k in range(len(prints)) if prints[k] in shared})
	del prints, owners
	def collect(chunk):
		met = []
		with _OpenedDirectories() as opened:
			lstat = functools.partial(_lstat_below, opened=opened) if grouped else os.lstat
			for position in chunk:
				path = entries[position]
				st, found = landed(path, None, lstat)
				met.extend(((lt.st_dev, lt.st_ino), path, landing) for landing, lt, _ in found
					if lt.st_nlink < 2 and hash((lt.st_dev, lt.st_ino)) in shared)
		return met
	by_file = {}
	for met in _looked_at(chunks(again), collect, max_workers):
		for file_id, path, landing in met:
			by_file.setdefault(file_id, []).append((path, landing))
	identity = {}
	def identity_of(path):
		if path not in identity:
			st = source_stat(path)
			identity[path] = st and (st.st_dev, st.st_ino)
		return identity[path]
	for file_id, sharing in by_file.items():
		if len(sharing) < 2:
			continue
		# A landing that is the source's own file is no other source's.
		sharing = [(path, landing) for path, landing in sharing if identity_of(path) not in (None, file_id)]
		if len({identity_of(path) for path, _ in sharing}) > 1:
			for path, landing in sharing:
				others = ', '.join(f'{other_landing} (from {other})' for other, other_landing in sharing if identity_of(other) != identity_of(path))
				not_held[path] = f'{landing} is one file with {others}: the destination took the names for one'
	return not_held

class _Joined:
	"""Several collections read as one, as often as asked, without a list of them all."""
	def __init__(self, *parts):
		self.parts = parts
	def __iter__(self):
		return itertools.chain(*self.parts)

def _looked_at(chunks, look, max_workers):
	"""look(chunk) for each of chunks (an iterator), yielded as each is done. Threads pay only where a stat waits (network
	storage, a cold disk): in GIL handoffs they cost more than a stat that does not. 100,000 files on a local disk took
	0.31 s in one thread and 0.55 s in 32 for a copy's check (3 us an entry), 0.72 s and 1.2 s for a move's (7 us); on NFS
	mounted actimeo=0, 10,000 took 6.4 s in one and 3.0 s in 4. So chunks are looked at here while each takes under 20 us
	an entry, and the rest in max_workers threads once one takes longer, with two chunks a thread in flight, so that the
	chunks are never all held at once.

	A pool region (_DEFER): a stop is acted on after each chunk, and within 1 s while a thread's chunk is awaited. Left by an
	exception, the threads are not joined (_ABANDONED): an lstat on a dead NFS mount never returns, and the run ends by
	os._exit (main())."""
	global _DEFER, _ABANDONED
	_DEFER += 1
	try:
		for chunk in chunks:
			started = time.monotonic()
			result = look(chunk)
			_check_stop()
			yield result
			if max_workers > 1 and time.monotonic() - started > 20e-6 * len(chunk):
				break
		else:
			return
		pool = concurrent.futures.ThreadPoolExecutor(max_workers)
		def settled(future):
			while True:
				try:
					return future.result(timeout=1)
				except concurrent.futures.TimeoutError:
					_check_stop()
		try:
			pending = deque()
			for chunk in chunks:
				pending.append(pool.submit(look, chunk))
				if len(pending) >= 2 * max_workers:
					result = settled(pending.popleft())
					_check_stop()
					yield result
			while pending:
				result = settled(pending.popleft())
				_check_stop()
				yield result
		except BaseException:
			_ABANDONED = True
			if sys.version_info >= (3, 9):
				pool.shutdown(wait=False, cancel_futures=True)
			else:
				pool.shutdown(wait=False)
			_LEFT.append(pool)
			raise
		pool.shutdown(wait=True)
		# Let go of it inside the region, as _pool does its executor.
		del pool
	finally:
		_DEFER -= 1

def remove_moved_sources(src_paths, file_list, sym_links, single_thread=False, max_workers=multiprocessing.cpu_count(),
		verbose=False, files_per_job=1, remove_force=False, exclude=None, root_ids=None, dests=None, dest_image=False):
	"""-rm with a destination (a move): remove what the copy listed, file_list and the links (sym_links' keys), then
	each source directory that is empty after that, deepest first. Anything the copy did not list stays, with the
	directories holding it: a file written to a source after the copy listed its directory, a special file, an excluded
	path. What stays, other than excluded paths, is named in a 'Move left entries' note. root_ids: {source root: its
	_directory_identity when the copy started}; a root no longer that one removes nothing (taken now when not given).
	dests, dest_image: where the copy went; given, each file and link whose landing does not hold it stays, as a
	'Destination clash' (_not_held)."""
	roots = []
	for src in src_paths:
		path = os.path.abspath(src)
		if not os.path.lexists(path):
			continue
		if exclude and is_excluded(path, exclude, os.path.isdir(path) and not os.path.islink(path)):
			print(f'Skipping excluded path: {path}')
			continue
		roots.append(path)
	root_ids = {root: (root_ids or {}).get(root, _directory_identity(root) if root_ids is None else None) for root in roots}
	# Each listed entry with the outermost source root it lies below, so its removal is checked from there down: a
	# lookup of the entry's ancestors (-sfl gives one root per file). Only a root that is a directory holds what lies below
	# it: lb/x named beside lb, a link, is a root of its own (opened by its path, through the link), whatever its spelling.
	root_set = set(roots)
	holders = {root for root in roots if os.path.isdir(root) and not os.path.islink(root)}
	def outermost_root(path):
		found, candidate = (path if path in root_set else None), path
		while True:
			parent = os.path.dirname(candidate)
			if parent == candidate:
				return found
			candidate = parent
			if candidate in holders:
				found = candidate
	pairs = []
	for path in set(file_list) | set(sym_links or ()):
		if not os.path.isabs(path):
			path = os.path.abspath(path)
		root = outermost_root(path)
		if root is not None:
			pairs.append((path, root))
	kept = _not_held([path for path, _ in pairs], src_paths, dests, dest_image, 1 if single_thread else max_workers) if dests else {}
	for path in sorted(kept):
		eprint(f'Destination clash: not removing {path}: {kept[path]}')
	pairs = [(path, root) for path, root in pairs if path not in kept]
	# What the listed removal tries: one it could not unlink is reported there, once; the directory pass does not name it again as
	# an entry the copy did not list (nor one kept, reported above).
	reported = {path for path, _ in pairs} | set(kept)
	listed = _items_below(pairs, {root: (root, root_ids[root], root_ids[root]) for root in roots})
	print(f"Removing the {len(listed)} files and links copied from {_sources_text(roots)} with {max_workers if not single_thread else '1'} workers")
	if not remove_force:
		_confirm("Do you want to continue? (y/n)", "Not removing files")
	# Nothing is removed for a run that was stopped.
	_check_stop()
	start_time = time.monotonic()
	# A named link goes last, after the trees too: a path named through it (lb/x, lb/d/) is reached while it is there.
	last = [item for item in listed if item[2] == '.' and item[0] not in holders and os.path.islink(item[0])]
	listed = [item for item in listed if item not in last]
	# The removal's line, as plain -rm's: drawn by the serial removal of the listed files and by the pass over the source
	# directories (in every mode); the pool's jobs show the "Deleted" bar.
	progress = _RemoveProgress()
	_remove_items(listed, single_thread, max_workers, verbose, files_per_job, progress=progress)
	# The pool's jobs drew the "Deleted" bar, not this line, whose first frame has been due since it began: drawn at once, the
	# pass over the directories would show an empty one (no count yet) after the bar's summary. Its first is half a second in.
	progress.due = time.monotonic() + _LINE_INTERVAL
	left = []
	for root in roots:
		# A root inside another one is walked with it.
		if not os.path.isdir(root) or os.path.islink(root) or outermost_root(root) != root:
			continue
		_, root_left, errors = _remove_tree_fd(root, root_ids[root], exclude, progress=progress)
		left.extend(path for path in root_left if os.path.abspath(path) not in reported)
		for directory, e in errors:
			if e.errno in (errno.ELOOP, errno.ENOTDIR, errno.ESTALE):
				eprint(f'Remove directory failed: not removing {directory}: it, or a directory on its path, is no longer what the copy listed ({e.strerror})')
			else:
				eprint(f'Remove directory failed: {directory}: {e}')
	if last:
		_remove_items(last, single_thread, max_workers, verbose, files_per_job, progress=progress)
	_end_line()
	if left:
		shown = ', '.join(pformat(path) for path in left[:10]) + (f' and {len(left) - 10} more' if len(left) > 10 else '')
		eprint(f'Move left entries: {len(left)} source entries the copy did not list (written during the move, or special '
			f'files) are left in place: {shown}')
	print(f"Time taken to remove files: {time.monotonic()-start_time:0.4f} seconds")
	# The copy's listings (cached) still show the removed sources.
	_get_file_list_cache.clear()

def get_dest_from_image(dest_image,mount_points: list,loop_devices: list,read_only=False):
	"""(where the -di image is mounted, None when it is not there yet; its mount point). read_only (a comparison): it is attached
	and mounted read-only, and neither repaired nor asked about."""
	if read_only and os.path.exists(dest_image):
		target_partition = get_largest_partition(_attach_disk(dest_image, True, loop_devices))
		dest = _mount_partition(target_partition, True, mount_points)
		if not dest:
			raise RuntimeError(f"Destination image broken: {target_partition} of {dest_image} cannot be mounted read-only; nothing compared")
		return dest, dest
	dest = ''
	target_mount_point = _mount_directory(mount_points)
	# see if dest_image file exist.
	# if it does, then we will setup a loop device and attempt to mount it.
	if os.path.exists(dest_image):
		print(f"Destination image {dest_image} exists, attempting to mount it.")
		# setup a loop device; a block device is mounted itself, as where it is mounted already: the two share one filesystem then
		target_loop_device_dest = _attach_disk(dest_image, False, loop_devices)
		target_partition = get_largest_partition(target_loop_device_dest)
		# mount the loop device to a temporary folder
		print(f"Mounting {target_partition} at {target_mount_point}")
		run_command_in_multicmd_with_path_check(_rw_mount_command(target_partition, target_mount_point),strict=False)
		# verify mount 
		if _is_mount_point(target_mount_point):  # (a device whose filesystem holds the mount point too is one as well)
			dest = target_mount_point + os.path.sep
		else:
			inStr = ''
			if sys.stdin.isatty():
				print("Destination image cannot be mounted, do you want to continue? (f/d/n)")
				print(f"f:  Fix {target_partition} \t:Try to fix the partition and mount it again ( default )")
				print(f"d:  Delete {dest_image} \t:Delete the old and create a new image (Warning: this will overwrite the existing image)")
				print("n:  Exit")
				inStr = multiCMD.input_with_timeout_and_countdown(15)
			if (not inStr) or inStr.lower().startswith('f'):
				try:
					# First find out the fs type
					fs_type = get_fs_type(target_partition)
					fix_fs(target_partition,fs_type)
					# mount it again
					run_command_in_multicmd_with_path_check(_rw_mount_command(target_partition, target_mount_point),strict=False)
					# verify mount
					if _is_mount_point(target_mount_point):
						dest = target_mount_point + os.path.sep
					else:
						raise RuntimeError("Destination image broken: Destination image cannot be mounted after fixing, exiting")
				except Exception as e:
					raise RuntimeError(f"Cannot fix destination image: Error fixing {target_partition}: {e}, exiting")
			elif inStr.lower().startswith('d') and target_loop_device_dest in loop_devices:  # an image file, never a device's node
				# Detached here, and not again by the cleanup: its number may be another program's by then.
				loop_devices.remove(target_loop_device_dest)
				detach_loop_device(target_loop_device_dest)
				delete_file_bulk([dest_image])
				dest = None
			else:
				raise RuntimeError("User requested stop: Exiting due to mount error")
	else:
		dest = None
	return dest , target_mount_point

def get_dest_from_path(dest_path,src_paths: list,src_path,can_be_none = False):
	dest = ''
	src_path = list(src_path)
	# How many sources were given, those that are not there too: where one lands does not hang on another's being there.
	given = len(src_path)
	if not dest_path:
		if can_be_none:
			return None
		if len(src_path) > 1:
			try:
				cwd = os.path.join(os.getcwd()) + os.path.sep
			except Exception:
				cwd = None
			inStr = ''
			if sys.stdin.isatty():
				print("Destination path not specified, do you want to continue? (l/y/n/...)")
				print(f"l:  {src_path[-1]} \t:Use last src_path in list ( default )")
				if cwd:
					print(f"y:  {cwd} \t:Use current working directory")
				print("n:  Exit")
				print("...:  Enter custom destination path")
				inStr = multiCMD.input_with_timeout_and_countdown(60)
			if (not inStr) or inStr.lower() == 'l':
				dest = str(src_path[-1])
				given -= 1
				src_paths.remove(dest) if dest in src_paths else None
				if not src_paths:
					raise RuntimeError(f"No source paths: only the destination {dest} is left, exiting")
				print(f"Destination path not specified, using {dest}")
			elif cwd and inStr.lower() == 'y':
				dest = cwd
				print(f"Destination path not specified, using {dest}")
			elif inStr.lower() == 'n':
				raise RuntimeError("User requested stop: Exiting due to no destination path specified")
			else:
				dest = inStr
		else:
			try:
				cwd = os.path.join(os.getcwd()) + os.path.sep
			except Exception:
				cwd = None
			inStr = ''
			if sys.stdin.isatty():
				print("Destination path not specified, src_path length is 1, do you want to continue? (y/n/...)")
				if cwd:
					print(f"y:  {os.getcwd() + os.path.sep} \t:Use current working directory ( default )")
				print("n:  Exit")
				print("...:  Enter custom destination path")
				inStr = multiCMD.input_with_timeout_and_countdown(60)
			if (not inStr) or cwd and inStr.lower() == 'y':
				dest = cwd
				print(f"Destination path not specified, using {dest}")
			elif inStr.lower() == 'n':
				raise RuntimeError("User requested stop: Exiting due to no destination path specified")
			else:
				dest = inStr
	else:
		dest = dest_path
	if not dest:
		return None
	try:
		dest = str(dest)
	except Exception:
		eprint(f"Dest path DataType error: Error converting dest_path {dest} to string, ignoring it")
		return None
	# Folded once, lexically, whichever word gave it, as the copy itself takes it (abspath) and as an exclude is (format_exclude):
	# l/../out is out, whatever l leads to, so no directory is made where a link before '..' leads. A trailing separator (copy into) is kept.
	trailing = dest.endswith(os.sep) or bool(os.altsep) and dest.endswith(os.altsep)
	dest = _one_root(os.path.normpath(dest))
	if trailing and not dest.endswith(os.sep):
		dest += os.sep
	# A list always means the destination is a directory, even with one entry.
	if _has_listed(src_paths):
		return dest if dest.endswith(os.path.sep) else dest + os.path.sep
	several = given > 1 or len(src_paths) > 1
	if not several and os.path.isdir(src_paths[0]) and not src_paths[0].endswith(os.path.sep) and not dest.endswith(os.path.sep):
		return _TakesContents(dest + os.path.sep)
	# A file named alone goes into a directory that exists (cp's rule), so the destination is that directory.
	if (several or src_paths[0].endswith(os.path.sep) or os.path.isdir(dest)) and not dest.endswith(os.path.sep):
		dest += os.path.sep
	return dest

def _where_open(dest):
	"""dest, a destination as it was named; where it leads to a descriptor of this process (/dev/stdout, /dev/fd/7, /proc/self/fd/7
	or a link to one: Linux), the path of what is open there: a pool's worker has descriptors of its own (forkserver, 3.14's
	default), and the number would lead it elsewhere. What has no path is named by this process's own entry, and is refused
	(_judge_landing); 0 to 2 are the workers' too, and stay as they were named."""
	path, own = os.path.abspath(dest), os.path.realpath('/proc/self/fd')
	try:
		for _ in range(40):  # (the links the kernel follows on one path)
			if not os.path.islink(path):
				break
			if os.path.realpath(os.path.dirname(path)) == own:
				number = os.path.basename(path)
				with contextlib.suppress(OSError):
					found = os.readlink(path)
					if os.path.samestat(os.stat(found), os.stat(path)):
						return found + dest[len(dest.rstrip(os.sep)):]
				return dest if number in ('0', '1', '2') else os.path.join(own, number)
			path = os.path.join(os.path.dirname(path), os.readlink(path))
	except OSError:
		pass
	return dest

def get_dests(dest_paths,dest_image,mount_points: list,loop_devices: list,src_paths: list,src_path,can_be_none = False,read_only = False):
	dests = []
	target_mount_point = ''
	if dest_image:
		if os.geteuid() != 0:
			eprint("Permission warning, mounting dest image likely requires root privileges, please expect errors if continuing. continuing in 5 seconds...")
			time.sleep(5)
		imgDest , target_mount_point = get_dest_from_image(dest_image,mount_points,loop_devices,read_only)
		if imgDest:
			dests.append(imgDest)
		elif dest_paths:
			print(f"Destination image {dest_image} does not exist, using dest_paths {dest_paths}")
	if dest_paths:
		for path in _path_words(dest_paths):
			pathDest = get_dest_from_path(path,src_paths,src_path,can_be_none=can_be_none)
			if pathDest:
				dests.append(pathDest)
	elif not target_mount_point:
		pathDest = get_dest_from_path(None,src_paths,src_path,can_be_none=can_be_none)
		if pathDest:
			dests.append(pathDest)
	# A directory named twice, by a link to it too, is one destination, by its first word (-d a -d a/): the door holds one way into it for
	# each file, and by two names -rme takes what lies there by the one for extra to the other.
	given_once = {}
	for dest in dests:
		given_once.setdefault(os.path.realpath(dest), dest)
	dests = list(given_once.values())
	if dests and all(isinstance(dest, _TakesContents) for dest in dests):
		src_paths[0] += os.path.sep  # nothing lands under its name: the run is that of 'src/'
	# get the str representation of the dests
	dest_str = '_'.join([os.path.basename(os.path.realpath(dest)) for dest in dests])
	if not dest_str:
		dest_str = 'undefined'
	return dests, dest_str, target_mount_point
	
def process_compare_file_list(src_paths: list, dests, max_workers = multiprocessing.cpu_count(),
							  parallel_file_listing = False,exclude=None,dest_image = None,diff_file_list = None,tar_diff_file_list = False,
							  append_hash = True,full_hash = False,src_image_roots = ()):
	# append_hash is kept for signature compatibility: live comparisons always use full entry states.
	dests = [dest for dest in dests if dest and os.path.exists(dest) and os.path.isdir(dest)]
	if not dests:
		raise RuntimeError(f"No destination paths in cpl: Destination image {dest_image} does not exist or dests {dests} is empty when comparing file lists, exiting")
	print(f"Comparing file list from {_sources_text(src_paths)} with {dests}")
	new_map, base_map = {}, {}
	if dest_image:
		for src in src_paths:
			if src in src_image_roots:
				# An image source and the -di image store, both mounted: patterns match '/' + the path inside each.
				src_new, src_base = build_rooted_maps(src, dests[0], exclude, max_workers, parallel_file_listing)
			else:
				src_new, src_base = build_store_maps(src, dests[0], exclude=exclude, max_workers=max_workers, parallel_file_listing=parallel_file_listing)
			new_map.update(src_new)
			base_map.update(src_base)
	else:
		# With image sources, patterns match '/' + the path inside each tree on both sides (as -diff -si -d DIR does).
		rooted = bool(src_image_roots)
		for src in src_paths:
			src_exclude = _rooted_excludes(exclude or (), src) if src in src_image_roots else exclude
			new_map.update(_source_entry_map(src, exclude=src_exclude, max_workers=max_workers, parallel_file_listing=parallel_file_listing))
		for dest in dests:
			dest_exclude = _rooted_excludes(exclude or (), dest) if rooted else exclude
			# (Where the contents alone land, they are compared under the source's name, as where the source lands.)
			prefix = _trim_prefix(src_paths[0] if isinstance(dest, _TakesContents) else dest)
			base_map.update(build_entry_map(dest, prefix, exclude=dest_exclude, max_workers=max_workers, parallel_file_listing=parallel_file_listing))
	print('-'*80)
	rows = compute_changes(new_map, base_map, full_hash=full_hash, max_workers=max_workers)
	report_changes(rows, diff_file_list, tar_diff_file_list)

def create_image(dest_image,target_mount_point,loop_devices: list,src_paths: list,mount_points, max_workers = multiprocessing.cpu_count(),
				parallel_file_listing = False,exclude=None,dest_image_size=0,init_size=None):
	if target_mount_point and dest_image:
		# This means we were supplied a dest_image that does not exist, we need to create it and initialize it
		returnMountPoints = []
		currentMountPoint = target_mount_point + os.path.sep
		copying = init_size is None  # -di; a patch has claimed the name of every volume (_claim_volume_names)
		if copying:
			# (Asked before the sources are sized.)
			first = 1 if os.path.islink(dest_image) else 0
			init_size = 0
			for src in src_paths:
				src = os.path.abspath(src + os.path.sep)
				_,_,size,_ = get_file_list(src, max_workers=max_workers,exclude=exclude,parallel_file_listing=parallel_file_listing)
				init_size += size
		needed = _align_up(int(1.05 * init_size + _FS_IMAGE_SLAG))
		number_of_images, image_file_size = _plan_dest_images(init_size, dest_image_size)
		if dest_image_size <= 0:
			print(f"Estimated content size {format_bytes(init_size)}B Creating {dest_image} with size {format_bytes(image_file_size)}B")
		elif number_of_images == 1:
			print(f"Destination image size {format_bytes(image_file_size)}B is larger than estimated content size {format_bytes(needed)}B, using {format_bytes(image_file_size)}B")
		else:
			print(f"Destination image size {format_bytes(image_file_size)}B is smaller than estimated content size {format_bytes(needed)}B, creating {number_of_images} images of size {format_bytes(image_file_size)}B")
		if copying:
			_claim_volume_names(dest_image, number_of_images, first)
		# Every volume is attached before the first is formatted, which can take a while: no name is looked up after that.
		images, attached = [_split_dest_image_name(dest_image, i) for i in range(number_of_images)], []
		for imageName in images:
			resize_image(imageName, image_file_size)
			attached.append(create_loop_device(imageName))
			loop_devices.append(attached[-1])
		for i, (imageName, target_loop_device_dest) in enumerate(zip(images, attached)):
			if i > 0:
				currentMountPoint = _mount_directory(mount_points) + os.path.sep
			# zero the superblocks
			print(f"Clearing {target_loop_device_dest} and create GPT partition table")
			run_command_in_multicmd_with_path_check(['dd','if=/dev/zero','of='+target_loop_device_dest,'bs=1M','count=16'])
			#run_command_in_multicmd_with_path_check(f"parted -s {target_loop_device_dest} mklabel gpt")
			#run_command_in_multicmd_with_path_check(['sgdisk','-Z',target_loop_device_dest])

			print(f"Loop device {target_loop_device_dest} created")
			target_partition = get_largest_partition(target_loop_device_dest) # should just return the loop device itself, but just in case.
			# format the partition
			# check if mkudffs is available and image file size is smaller than 8 TiB
			# if shutil.which('mkudffs') and image_file_size < 8 * 1024 * 1024 * 1024 * 1024:
			# 	print(f"Formatting {target_partition} as udf")
			# 	run_command_in_multicmd_with_path_check(f"mkudffs --utf8 --media-type=hd --blocksize=2048 --lvid=HPCP_disk_image --vid=HPCP_img --fsid=HPCP_img --vsid=HPCP_img {target_partition}")
			# format with xfs if it is available and size bigger then 300 MiB
			if shutil.which('mkfs.xfs') and image_file_size > 300 * 1024 * 1024:
				print(f"Formatting {target_partition} as xfs")
				run_command_in_multicmd_with_path_check(['mkfs.xfs','-f',target_partition])
			else:
				print(f"Formatting {target_partition} as ext4")
				run_command_in_multicmd_with_path_check(['mkfs.ext4','-F',target_partition])
			# mount the loop device to a temporary folder
			print(f"Mounting {target_partition} at {currentMountPoint}")
			run_command_in_multicmd_with_path_check(["mount",target_partition,currentMountPoint],strict=False)
			# verify mount
			if not os.path.ismount(currentMountPoint):
				raise RuntimeError(f"Cannot mount destination image: Destination image {imageName} cannot be mounted, exiting.")
			returnMountPoints.append(currentMountPoint)
		return returnMountPoints
	else:
		raise RuntimeError("No destination image path: Destination path not specified, exiting.")

def _sync_implied_parents(src, dests, synced):
	"""Make the directories above a _ListedSource's landing in each of dests that are missing, top first, with their
	sources' metadata, and those where a link, FIFO or node is (_dest_directory replaces it). A directory or a file that
	exists is left as it is: it is not this run's to change.
	synced: the landings looked at so far in this run (one look each). Returns the finish's records (finish_directories)."""
	parents = []
	records = []
	for source, landing in _implied_parents(src):
		if landing in synced:
			break
		synced.add(landing)
		parents.append((source, landing))
	for source, landing in reversed(parents):
		# A link (or a FIFO, a node) there is a name of the tree, which the directory replaces (_dest_directory).
		missing = [path for path in (os.path.join(dest, landing) for dest in dests) if not os.path.isdir(path) or os.path.islink(path)]
		missing = [path for path in missing if not (os.path.lexists(path) and stat.S_ISREG(os.lstat(path).st_mode))]
		if missing:
			# A link to a directory (lnk/f) is made from the directory it leads to: the link itself has no mode to keep.
			records += _sync_directory(os.path.realpath(source) if os.path.islink(source) and os.path.isdir(source) else source, missing)[3]
	return records

def _copy_job(source, dests, dest_image=None):
	"""(src, its destinations, the destinations it must not take) as a copy job names them: 'path/' for a directory, as is
	for a file or a symlink. A destination the operator named that is a device node the copy would replace
	(_would_unlink_device) is not among its destinations, so each file lands on the others, and the job has none left only
	when every one is such a node. A name any of dests gives counts as named."""
	src = os.path.abspath(source)
	directory = os.path.isdir(src) and not os.path.islink(src)
	if directory:
		src += os.path.sep
	kept, refused = [], []
	named = {os.path.abspath(dest) for dest in dests}
	for dest in dests:
		actual = _source_dest(source, dest, bool(dest_image))
		# A directory onto a node is refused by its directory sync, which says so (it replaces nothing). A landing on a name
		# any -d gives counts (-d out/ -d out/n), not only the one -d names with its own.
		if not directory and actual in named and _would_unlink_device(src, actual):
			refused.append(actual)
		else:
			kept.append(actual)
	return src, kept, refused

def _same_or_below(path, root):
	"""True when path is root or lies below it, by their spelling."""
	return (path.rstrip(os.sep) + os.sep).startswith(root.rstrip(os.sep) + os.sep)

def _roots_overlap(roots):
	"""True when two of roots (paths) are the same or one lies below the other. Ended with a separator and sorted, the
	paths below a root follow it directly, so each one is compared with its neighbour only."""
	ordered = sorted(root.rstrip(os.path.sep) + os.path.sep for root in roots)
	return any(below.startswith(root) for root, below in zip(ordered, ordered[1:]))


# What lets a probe be made, by why it could not be.
_PROBE_FIXES = {errno.EACCES: 'make it writable', errno.EPERM: 'make it writable', errno.EROFS: 'mount it read-write',
	errno.ENOSPC: 'free some space there', errno.EDQUOT: 'free some of the quota'}

# Why a directory cannot hold a name: no other place fixes that.
_REFUSED_NAME = (errno.EINVAL, errno.EILSEQ, errno.ENAMETOOLONG)

def _ask_names(directory, names):
	"""Which of names, spellings that fold alike (_folded), does directory take for one name? ({name: the first of names it is
	one name with, itself when there is none}, {name: why that cannot be asked}), each name in one of them. No call answers that
	for every filesystem (a directory's flag on ext4, the mount's on vfat, the server's on SMB, each with rules of its own), nor
	does a file's number (exFAT through FUSE numbers each spelling), so it is asked by doing it: each name is made as a
	directory, all at once, in a new directory made beside what is there; a name that is there already is one name with the one
	that holds it. Only where nothing can be made does a listing answer. The undo is rmdir alone, of the names made and then of
	the probe, so no file and nothing that holds anything can go, whatever stands at those names by then. Who may write the
	directory may decide the answer (docs/limitations.md). The directory keeps its times where the runner owns it or is root
	(another who may write it cannot set them back). SIGINT, SIGTERM and SIGHUP wait until the probe is gone where the platform
	can hold them back (not Windows); SIGKILL cannot (docs/limitations.md), and a signal sent while another thread exists may
	reach it."""
	answers, why = {}, {}
	probe = '.hpcp-case-probe-%d-%s' % (os.getpid(), uuid.uuid4().hex)
	held = signal.pthread_sigmask(signal.SIG_BLOCK, _STOPS) if hasattr(signal, 'pthread_sigmask') else None
	try:
		base = probe_base = None
		try:
			# Relative to descriptors where the platform can (Linux, macOS, the BSDs): a name then costs its own length, never the
			# probe's full path (a landing near PATH_MAX). The directory's by O_PATH where there is one: search permission is
			# enough. Without it (macOS) the open reads; a directory the runner may search and not read (the runner's own 0311,
			# another user's drop box 0733) is held by O_SEARCH, and one of the runner's own with neither (0207, 0007, 0047) once
			# the probe has given it its owner bits, below. By path only where neither opens (Windows; a Python without
			# os.O_SEARCH), where the undo's rmdir still removes nothing but an empty directory. The times it keeps are those of
			# what it holds: a link put at its name before the open leads to a directory that keeps its own.
			base = directory
			if _ASK_BY_FD:
				try:
					base = os.open(directory, _PARENT_FLAGS)
				except PermissionError:
					if _PARENT_FLAGS & getattr(os, 'O_PATH', 0):
						raise
					try:
						base = os.open(directory, os.O_SEARCH | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_CLOEXEC', 0))
					except (AttributeError, OSError):
						pass
			st = os.fstat(base) if isinstance(base, int) else os.stat(directory)
			try:
				os.mkdir(*_at(base, probe), 0o700, **_fd_of(base))
			except PermissionError:
				# The runner's own directory shut to its owner (0607, which a non-root copy or move gives one at its end and
				# leaves after a skipped or stopped removal; on the read route also 0207, 0007 and 0047): owner search for the
				# probe, as the door gives it (_owner_search, _owner_read), the finish setting the exact mode again where it
				# sets one (not under -nds or -co, nor in a destination named with -d that no source directory lands on: it
				# keeps owner rwx). By path where no /proc turns an O_PATH descriptor into one that fchmod takes (macOS: base is
				# its path; Linux without /proc: an O_PATH descriptor, which fchmod refuses). Another user's directory, or one
				# with search (0555), stays refused, and so does a mode without owner read on Linux without /proc (no lchmod).
				if not _owner_search_of(base if _PATH_FDS else directory, directory):
					parent, leaf = os.path.split(os.path.abspath(directory))
					if _PATH_FDS or not _owner_read(parent, leaf):
						raise
					if _ASK_BY_FD and not isinstance(base, int):
						base = os.open(directory, _PARENT_FLAGS)  # its owner may read it now: held from here on
						st = os.fstat(base)
				os.mkdir(*_at(base, probe), 0o700, **_fd_of(base))
		except OSError as e:
			failed = e
		else:
			made = []
			failed = None
			try:
				try:
					probe_base = os.open(probe, _BELOW_FLAGS, dir_fd=base) if isinstance(base, int) else os.path.join(directory, probe)
				except OSError as e:
					failed = e
				else:
					failed = _make_names(probe_base, directory, names, made, answers, why)
			finally:
				# rmdir alone, of the names this call made and then of the probe: it removes nothing but an empty directory (on
				# Windows also a link to a directory, never what it leads to), so
				# whatever stands at those names by now (a directory or a link put there; by path, what a link leads to), no
				# file and nothing that holds anything goes (an empty directory put there can: whoever put it could remove it).
				undoing = [functools.partial(os.rmdir, *_at(probe_base, name), **_fd_of(probe_base)) for name in made]
				undoing.append(functools.partial(os.rmdir, *_at(base, probe), **_fd_of(base)))
				# The times of the directory held, not of what stands at its name by now: relative to its descriptor ('.', which
				# an O_PATH descriptor serves without /proc, where futimens refuses one). By path where nothing is held.
				if isinstance(base, int) and os.utime in os.supports_dir_fd:
					undoing.append(functools.partial(os.utime, '.', dir_fd=base, ns=(st.st_atime_ns, st.st_mtime_ns)))
				else:
					undoing.append(functools.partial(os.utime, directory, ns=(st.st_atime_ns, st.st_mtime_ns)))
				for undo in undoing:
					try:
						undo()
					except OSError:
						pass
				if isinstance(probe_base, int):
					os.close(probe_base)
		finally:
			if isinstance(base, int):
				os.close(base)
		if failed is not None:
			answers.clear()
			why.clear()
			try:
				listed = set(os.listdir(directory))
			except OSError:
				listed = set()
			for name in names:
				if name in listed:
					answers[name] = name
				else:
					why[name] = f'nothing can be made in {directory} to ask it ({failed.strerror}): {_PROBE_FIXES.get(failed.errno, "let directories be made there")} and run again'
	finally:
		if held is not None:
			signal.pthread_sigmask(signal.SIG_SETMASK, held)
	return answers, why

# The name probe is made relative to descriptors where every call it makes takes one (not Windows).
_ASK_BY_FD = (os.mkdir in os.supports_dir_fd and os.open in os.supports_dir_fd and os.unlink in os.supports_dir_fd and
	os.rmdir in os.supports_dir_fd and os.listdir in os.supports_fd)
# The node probe's (_settle_identical's): the same, and only with O_PATH, which holds a directory the runner may write and not read.
_PROBE_BY_FD = _ASK_BY_FD and bool(getattr(os, 'O_PATH', 0))

def _at(base, name):
	"""(name,) relative to base, a directory's descriptor, or (its path,) below base, a path."""
	return (name,) if isinstance(base, int) else (os.path.join(base, name),)

def _fd_of(base):
	return {'dir_fd': base} if isinstance(base, int) else {}

def _make_names(probe, directory, names, made, answers, why):
	"""Make each of names as a directory in probe (a descriptor or a path: _at), the new directory _ask_names made in
	directory, filling answers and why, and made with each name mkdir made, in order: only those are removed. The error that
	stopped it, or None."""
	numbers = {}  # (_holder: each made name's number, read once a call)
	for name in names:
		try:
			os.mkdir(*_at(probe, name), 0o700, **_fd_of(probe))
		except FileExistsError:
			# Made, not looked up: vfat with iocharset=utf8 finds only the one spelling, and still refuses the other.
			holder, reasons = (made[0], ()) if len(made) == 1 else _holder(probe, directory, name, made, numbers)
			if holder is None:
				why[name] = '; '.join([f'{directory} takes {name} for a name it holds, and cannot say which'] + list(dict.fromkeys(reasons)))
			else:
				answers[name] = holder
			continue
		except OSError as e:
			if e.errno in _REFUSED_NAME:
				why[name] = f'{directory} refuses the name {name} ({e.strerror}), so it cannot hold it'
				continue
			return e
		made.append(name)
		answers[name] = name
	return None

def _number(probe, name):
	"""(st_dev, st_ino) of name in probe, never following a link; None where it cannot be read, or where the filesystem gives
	no number (0), which must not make every name the same."""
	try:
		st = os.stat(*_at(probe, name), follow_symlinks=False, **_fd_of(probe))
	except OSError:
		return None
	return (st.st_dev, st.st_ino) if st.st_ino else None

def _holder(probe, directory, name, made, numbers):
	"""Which of made, the names made in probe (_make_names) so far, holds name, that is there already, and why the questions
	that could not say could not: (the name or None, reasons). Equal numbers prove one directory (each made name's is read
	once, into numbers: a group can be hundreds of names, and over NFS each is a round trip). Where none is equal (exFAT
	through FUSE numbers each spelling) or name is not found (vfat with iocharset=utf8 looks up only the spelling it made),
	each one is asked on its own."""
	number = _number(probe, name)
	if number is not None:
		for other in made:
			if other not in numbers:
				numbers[other] = _number(probe, other)
			if numbers[other] == number:
				return other, ()
	reasons = []
	for other in made:
		answers, why = _ask_names(directory, [other, name])
		if answers.get(name) == other:
			return other, ()
		reasons.extend(why.values())
	return None, reasons

# Default_Ignorable_Code_Point: ext4 and f2fs passed over these until Linux 6.14.
_IGNORABLE = re.compile('[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0'
	'\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]')

# vfat and exFAT drop the dots that end a name: 'a.' is 'a'.
_TRAILING_DOTS = re.compile(r'\.+(?=%s|$)' % re.escape(os.sep))

def _folded(path):
	"""What two paths have in common when some filesystem could read them as one: a wide net, as the filesystem itself is asked
	about what it catches (_ask_names). Read as UTF-8 whatever the locale: under C, Python 3.6 holds 'É' as two escapes, which
	nothing folds. A name that is not UTF-8 is in a legacy encoding (cp1251, koi8-r, latin-1), which a filesystem mounted with
	that charset folds by its own table: there any letter, ASCII too ('i' and iso8859-9 'İ'), any byte past ASCII, and the
	punctuation that ends a double-byte character (cp932 'а' is 84 70, 'А' 84 40), may be another's case, so each is one mark,
	even where a few of them happen to make a UTF-8 character ('Пё' in cp1251), which its other case does not. Dotless 'ı' is 'i': a vfat with codepage 850 or 857 gives 'kız.txt' the short name 'KIZ.TXT'."""
	raw = os.fsencode(path)
	try:
		path = raw.decode('utf-8')
	except UnicodeDecodeError:
		path = os.sep.join(_legacy_name(name) for name in raw.split(os.fsencode(os.sep)))
	path = _IGNORABLE.sub('', unicodedata.normalize('NFD', unicodedata.normalize('NFD', path).casefold().replace('\u0131', 'i')))
	# Most names have a dot, and few end one: the pattern runs for those only.
	return _TRAILING_DOTS.sub('', path) if path.endswith('.') or '.' + os.sep in path else path

# In a name that is not UTF-8, the bytes a mount's own table may take for another's case: ASCII letters, every byte past ASCII,
# and 40-7E, which can end a double-byte character in the kernel's cp932, cp936, cp949 and cp950 ('@[\]^_`{|}~' among them).
# Digits and the punctuation below 40 never do there; they keep names of one length apart.
_LEGACY_MARKS = dict.fromkeys([*range(0x40, 0x7f), *range(0x80, 0x100)], '\ufffd')

def _legacy_name(name):
	"""A name of a path that is not UTF-8 as a whole, as _folded reads it: as UTF-8 where it is, else its digits and punctuation
	as they are and every other byte as the one mark U+FFFD."""
	try:
		return name.decode('utf-8')
	except UnicodeDecodeError:
		return name.decode('latin-1').translate(_LEGACY_MARKS)

def _names_may_fold(jobs, listing):
	"""The landings of jobs (of _settle_destinations) that another landing matches in everything but spelling: none when no two
	differ only in what _folded leaves out. A directory source is listed for it, which costs nothing: the copy reuses the
	listing. A file's landing brings the directories above it, which a listed path (l/x/f) makes: l/x meets a file l/X."""
	seen, shared, above = {}, set(), set()
	for src, actual_dests, directory, _, _ in jobs:
		landings = [actual_dests[0]]
		if directory:
			files, links, _, folders = listing(src)
			src_root, dest_root = src.rstrip(os.sep), actual_dests[0].rstrip(os.sep)
			landings = (dest_root + path[len(src_root):] for path in itertools.chain(files, links, folders))
		else:
			# Up to the first one already counted: a list's files share their directories.
			parent = os.path.dirname(actual_dests[0])
			while parent not in above and parent != os.path.dirname(parent):
				above.add(parent)
				landings.append(parent)
				parent = os.path.dirname(parent)
		for landing in landings:
			first = seen.setdefault(_folded(landing), landing)
			if first != landing:
				shared.update((first, landing))
	return shared

def _would_unlink_device(src, dest):
	"""True when a copy of src to dest would take the name of the device node that dest is, or leads to (a link to a disk
	is the disk to whoever writes through it). cp -a (_cp_flags) unlinks what is there for anything but a regular file; a
	regular file writes through, unless dest has other names, which goes first either way. Not when src is a link, which
	runs no cp (create_sym_links leaves a name alone), nor when src is a node of the same kind and number, which would only
	make the node again."""
	try:
		src_st, dest_st = os.lstat(src), os.stat(dest)
	except OSError:
		return False
	src_mode, dest_mode = src_st.st_mode, dest_st.st_mode
	if not (stat.S_ISBLK(dest_mode) or stat.S_ISCHR(dest_mode)) or stat.S_ISLNK(src_mode):
		return False
	if stat.S_IFMT(src_mode) == stat.S_IFMT(dest_mode) and src_st.st_rdev == dest_st.st_rdev:
		return False
	return not stat.S_ISREG(src_mode) or dest_st.st_nlink > 1

def _settle_destinations(src_paths, dests, dest_image=None, directory_only=False, exclude=None, max_workers=1, parallel_file_listing=False,
		remove=False, places=None):
	"""Everything decided before a copy starts, so the answer is the same in every copy mode, for arguments and lists.

	The rule, on real paths and on what the copy really takes: a run is refused when a file would land on a source file
	(its own too, in a move), unless, in a copy, that file belongs to a directory that lands on itself, which reads and
	writes nothing. cp rewrites a file in place, so another cp reading it gets nothing or a part, and a move then removes
	the path that held the other content. A landing where no source has a file is safe, inside a source's tree too: a
	move removes only what it listed. Refused as 'Destination clash' (213), or 'Invalid arguments' (241) for a whole
	source moved onto or into itself. -do copies no file and -di lands in its own image, so neither looks.

	Who then writes each destination file when sources share one, in source order, with symlinks counted as files:
	  * two files that land together because directory sources merge: the later source wins (an overlay, as a sequential
	    copy always gave), counted for each file that ends up replaced;
	  * a file named directly (an argument, a list entry) on either side: a clash. The first stays, as cp refuses to
	    overwrite a file it just created, and it is reported;
	  * a file where another source makes a directory (itself, or the directory a listed path implies): the directory
	    stays, whichever came first, and the file is reported as a clash (cp would nest it, or fail);
	  * a file that would take the name of a device node the destination names itself (-d /dev/sdb): the node stays, the
	    file lands on the other destinations (_copy_job) with a note; with none left it is reported as a clash and nothing is copied.
	    Below a destination a node is a file of the tree, and a source replaces it;
	  * two names that differ in spelling and that the directory they land in takes for one name (_names_may_fold, then
	    _RealPlaces asks it, in every destination, once about all the spellings of that name it gets, and finds which may
	    meet by bucket): a clash even between directory sources, and in
	    one tree, as nothing says which the operator meant. The first stays, by source and then by name, so a rerun keeps
	    the same one. Directories that differ only in case merge, as they will there.
	A source met again at its own place is no clash.

	Cost: each directory source is listed, which the copy would do next, and every name is folded in memory. Files are
	compared when two real roots meet (all of them), or only those whose names fold alike with another spelling (a pair
	anywhere in a tree costs that pair, not every file, and a name spelled n ways costs one probe of n names); a copy with
	disjoint roots and no such pair compares none. Up to
	there a file source costs what its parent directory costs (_RealPlaces). Nothing below a destination is followed: a
	link there is replaced by what the source has there (_dest_directory), so it hides no landing. Listings are cached, so the copy reads the same
	ones. Returns ({job: paths it must not copy}, files a later source replaced, the jobs of directories that land
	on themselves, which run no copy), a job being (its src, tuple(its dests))."""
	dropped = {}
	in_place = set()
	places = places or _RealPlaces()
	named = [os.path.abspath(dest) for dest in dests]
	def rooted(path, whole=False):
		"""Where a copy to path really writes, from the destination it lies in (_RealPlaces.landing)."""
		root = max((dest for dest in named if path == dest or path.startswith(dest.rstrip(os.sep) + os.sep)), key=len, default=path)
		return places.landing(root, path, whole)
	def listing(src):
		return get_file_list(src, max_workers=max_workers, exclude=exclude, parallel_file_listing=parallel_file_listing and max_workers != 1)
	# (src, its destinations, is it a directory, its real place, its real landing in each destination)
	jobs = []
	taken = []
	for source in src_paths:
		src, actual_dests, refused = _copy_job(source, dests, dest_image)
		if exclude and is_excluded(src, exclude):
			continue
		taken.extend((src, dest, tuple(actual_dests)) for dest in refused)
		if not actual_dests:
			continue
		directory = src.endswith(os.path.sep)
		root = src.rstrip(os.path.sep) or os.path.sep
		if directory:
			real, lands = places.directory(root), [rooted(dest, True) for dest in actual_dests]
		else:
			real, lands = places.place(src), [rooted(dest) for dest in actual_dests]
		if remove:
			for land in lands:
				# Every file is identical to itself, so the copy skips it and the removal would delete the only copy (9.72 did).
				# Nor may it be the same file under another spelling (X onto x, D into d/sub where the directory folds): asked of the
				# directory, as two spellings of one directory can have two numbers (exFAT through FUSE).
				if _same_or_below(land, real) or _holds_in_another_spelling(real, land, places) is not False:
					raise RuntimeError(f'Invalid arguments: -rm would move {root} onto itself ({land} is it or lies inside it); '
						'nothing is copied or removed')
		# Tuples of strings: the cyclic GC does not track them, so a million entries cost no collection time (lists did: about
		# 0.4 s a full collection per million, run several times while they were built).
		jobs.append((src, tuple(actual_dests), directory, real, tuple(lands)))
		if directory and real in lands:
			in_place.add((src, tuple(actual_dests)))
	if directory_only:
		# Nothing is copied.
		return dropped, 0, set()
	for src, dest, left in dict.fromkeys(taken):
		if left:
			# The file lands on another destination: the run goes on as any other.
			print(f'Note: {dest} is a device, and copying {src} would replace it: leaving it out; it goes to {", ".join(left)}')
		else:
			eprint(f'Destination clash: {dest} is a device, and copying {src} would replace it: not copying it. '
				'-dd clones a disk; remove the node to replace it')
	# A source whose landing lies below the landing of a link source (lb at out/lb, and lb/x at out/lb/x): the link is copied,
	# the path through it is a clash, so the outcome never hangs on which copy runs first. (A file there gives way to the
	# directory a path below it makes: add_directory, below.)
	singles = {}
	for src, actual_dests, directory, _, _ in jobs:
		if not directory and os.path.islink(src):
			for dest in actual_dests:
				singles.setdefault(dest, src)
	for src, actual_dests, directory, _, _ in jobs if singles else ():
		for dest in actual_dests:
			parent = os.path.dirname(dest.rstrip(os.sep))
			while parent not in singles and parent != os.path.dirname(parent):
				parent = os.path.dirname(parent)
			if parent in singles:
				above = singles[parent]
				eprint(f'Destination clash: {dest.rstrip(os.sep)} lies below {parent}, where this run puts the link {above}: '
					f'not copying {src.rstrip(os.sep)}')
				dropped.setdefault((src, tuple(actual_dests)), set()).add(src)
				break
	folds = _names_may_fold(jobs, listing)
	roots = [land for job in jobs for land in job[4]]
	# An image is a tree of its own. A source that holds its mount point (hpcp / -di) reads what an earlier run put there.
	if not dest_image:
		roots.extend(job[3] for job in jobs)
	overlap = _roots_overlap(roots)
	if not folds and not overlap:
		return dropped, 0, in_place
	def files_of(job):
		"""(path, its place, where it lands in each destination) for each file of job that the copy really takes: the listing's."""
		src, actual_dests, directory, real, _ = job
		if directory:
			src_root, real_root = src.rstrip(os.path.sep), real.rstrip(os.path.sep)
			dest_roots = [dest.rstrip(os.path.sep) for dest in actual_dests]
			files, links = listing(src)[:2]
			entries = ((path, real_root + path[len(src_root):], [dest_root + path[len(src_root):] for dest_root in dest_roots]) for path in itertools.chain(files, links))
		else:
			entries = ((src, real, actual_dests),)
		for path, place, targets in entries:
			# Where no root meets another, only a file whose name is shared can clash: the rest are not resolved.
			if overlap or targets[0] in folds:
				yield path, place, [rooted(target) for target in targets]
	if not dest_image:
		reads = {}
		for job in jobs:
			for path, place, landings in files_of(job):
				if remove and place in landings:
					raise RuntimeError(f'Destination clash: {path} would land on itself at {place}; nothing is copied or removed')
				if not (job[2] and job[3] in job[4]):
					reads[place] = path
		# A source file can be landed on in another spelling too, where the directory takes the two for one name, or cannot
		# say. Every file read is folded: no cheaper rule says which spellings a filesystem joins (lower() keeps a final sigma apart from a sigma).
		folded_reads = {}
		for read in reads:
			folded_reads.setdefault(_folded(read), []).append(read)
		meets = {}
		for job in jobs:
			for path, place, landings in files_of(job):
				if place not in landings:
					for land in landings:
						if land in reads:
							raise RuntimeError(f'Destination clash: {path} would land on {land}, which is the source file {reads[land]}; '
								'nothing is copied or removed')
						folded = _folded(land)
						if folded in folded_reads:
							meets.setdefault(folded, []).append((path, place, land))
		for folded, lands in meets.items():
			places.expect(itertools.chain(folded_reads[folded], (land for _, _, land in lands)))
			alike_reads = {}
			for read in folded_reads[folded]:
				alike_reads.setdefault(places.bucket(read), []).append(read)
			for path, place, land in lands:
				for read in alike_reads.get(places.bucket(land), ()):
					answer = read != place and places.same_place(land, read)
					if answer:
						raise RuntimeError(f'Destination clash: {path} would land on {land}, which is the source file {reads[read]}; '
							'nothing is copied or removed')
					if answer is None:
						raise RuntimeError(f'Destination clash: {path} may land on the source file {reads[read]}: {land} and {read} may be one '
							f'name, and the destination cannot be asked: {places.cannot_ask(land, read)}; nothing is copied or removed')
	replaced = 0
	holders = {}
	# The directories the sources make at the destinations. Those of the other destinations count where names fold alike: a
	# file can meet a directory of another source in any destination it may go to (files spill, -rds picks at random), and
	# only a later one may take the two for one name.
	dirs = set()
	def clash(path, job, why):
		eprint(f'Destination clash: {why}, not copying {path} over it')
		dropped.setdefault(job, set()).add(path)
	def spelled(path, job):
		"""Where path, a file of a directory job, lands in each destination of the job, as the source spells it."""
		root = job[0].rstrip(os.path.sep)
		return [dest.rstrip(os.path.sep) + path[len(root):] for dest in job[1]]
	def alike(path, job, pairs):
		"""pairs: (where the file it meets lands, where path lands), one for each destination. A clash, said for the first
		destination where the directory takes them for one name or cannot say, when there is one (True then)."""
		answers = [places.same_place(*pair) for pair in pairs]
		for answer in (True, None):
			if answer in answers:
				theirs, ours = pairs[answers.index(answer)]
				clash(path, job, f'{ours} and {theirs} are one name where the destination folds case' if answer else
					f'{ours} and {theirs} may be one name, and the destination cannot be asked: {places.cannot_ask(theirs, ours)}')
				return True
		return False
	def add_directory(path):
		"""path and the directories above it are directories at the destination: a file held there gives way."""
		while path not in dirs:
			dirs.add(path)
			held = holders.get(path)
			if held is not None and not os.path.islink(held[0]):
				del holders[path]
				clash(held[0], held[1], f'{path} is a directory of another source')
			parent = os.path.dirname(path)
			if parent == path:
				return
			path = parent
	for entry in jobs:
		src, actual_dests, directory, _, lands = entry
		job = (src, tuple(actual_dests))
		# Only names that fold alike are checked against the other destinations' directories.
		count_later = folds and len(lands) > 1
		if directory:
			src_root = src.rstrip(os.path.sep)
			for dest, land in zip(actual_dests, lands) if count_later else [(actual_dests[0], lands[0])]:
				add_directory(land)
				dest_root = dest.rstrip(os.path.sep)
				for folder in listing(src)[3]:
					add_directory(rooted((dest_root + folder[len(src_root):]).rstrip(os.path.sep), True))
		else:
			add_directory(os.path.dirname(lands[0]))
			for land in lands[1:] if count_later else ():
				add_directory(os.path.dirname(land))
		for path, place, landings in sorted(files_of(entry)) if folds else files_of(entry):
			if directory and place in landings:
				continue
			dest = landings[0]
			held = holders.get(dest)
			if dest in dirs and not os.path.islink(path):
				clash(path, job, f'{dest} is a directory of another source')
			elif held is None:
				holders[dest] = (path, job, directory, landings)
			elif held[0] == path:
				continue
			elif directory and held[2]:
				# Only one spelling is an overlay: two that the directory reads as one name are the clash of two names, which
				# an existing directory in the one case would hide (places.directory gave both its place).
				if alike(path, job, [pair for pair in zip(spelled(held[0], held[1]), spelled(path, job)) if pair[0] != pair[1] and _folded(pair[0]) == _folded(pair[1])]):
					continue
				dropped.setdefault(held[1], set()).add(held[0])
				replaced += 1
				# The same source met again (a/ b/ a/) wins back what it lost on the way: counted once, by its end.
				lost = dropped.get(job)
				if lost and path in lost:
					lost.discard(path)
					replaced -= 1
				holders[dest] = (path, job, directory, landings)
			else:
				clash(path, job, f'{dest} is already copied from {held[0]}')
	if folds:
		made = {}
		for path in dirs:
			made.setdefault(_folded(path), []).append(path)
		names = [_folded(dest) for dest in holders]
		count = Counter(names)
		# Only names that meet another are compared, and each directory is asked about all its spellings of one at once.
		shared = [(name, held) for name, held in zip(names, list(holders.items())) if count[name] > 1 or name in made]
		# The fold of each landing, in each destination: the first is the holder's own.
		landing_names = [[name] + [_folded(land) for land in held[1][3][1:]] for name, held in shared]
		places.expect(itertools.chain.from_iterable(itertools.chain(held[1][3], *(made.get(key, ()) for key in keys)) for keys, (_, held) in zip(landing_names, shared)))
		directories = {}
		for key in {key for keys in landing_names for key in keys}:
			for path in made.get(key, ()):
				directories.setdefault(places.bucket(path), []).append(path)
		kept = {}
		for order, (name, (dest, (path, job, _, landings))) in enumerate(shared):
			buckets = [places.bucket(land) for land in landings]
			if not os.path.islink(path):
				# In every destination: the file may go to any of them.
				verdicts = {}
				for land, key in zip(landings, buckets):
					for place in directories.get(key, ()):
						verdicts.setdefault(places.same_place(land, place), (land, place))
				if True in verdicts:
					clash(path, job, f'{verdicts[True][0]} is a directory of another source where the destination folds case')
					continue
				if None in verdicts:
					land, place = verdicts[None]
					clash(path, job, f'{land} and {place} may be one name, and the destination cannot be asked: {places.cannot_ask(land, place)}')
					continue
			# The first, in order, that is one name with it in any destination, or may be.
			firsts = sorted({first[0]: first for index, key in enumerate(buckets) for first in kept.get((index, key), ())}.values())
			if not any(alike(path, job, list(zip(first_landings, landings))) for _, first_landings in firsts):
				for index, key in enumerate(buckets):
					kept.setdefault((index, key), []).append((order, landings))
	return dropped, replaced, in_place

def process_copy(src_paths: list, dests:list = [], single_thread = False, max_workers = multiprocessing.cpu_count(),verbose = False, 
				directory_only = False,no_directory_sync = False, full_hash = False, files_per_job = 1, parallel_file_listing = False,
				exclude=None,dest_image = None,batch = False, exit_not_enough_space = False, dropped = None, in_place = ()):
	"""dropped, in_place: what _settle_destinations decided (hpcp() settles them first). Returns (the files, {link: dests},
	the directory sync's records for the finish: finish_directories)."""
	total_file_list = set()
	total_sym_links = {}
	dir_records = []
	taskCtr = 0
	argDest = dests.copy()
	if batch:
		print(f"Copying from {_sources_text(src_paths)} to {dests}")
	max_workers = max_workers if not single_thread else 1
	cs = copy_scheduler(max_workers=max_workers,full_hash=full_hash,verbose=verbose,files_per_job=files_per_job,parallel_file_listing=parallel_file_listing,exclude=exclude,exit_not_enough_space=exit_not_enough_space,
		dropped=dropped)
	synced_parents = set()
	for source in src_paths:
		taskCtr += 1
		src, dests, _ = _copy_job(source, argDest, dest_image)
		if not dests:
			# Every destination is a device it would replace (_settle_destinations said so).
			continue
		if src in (dropped or {}).get((src, tuple(dests)), ()):
			# A named source that was refused has nothing left to copy: listing it would only report it a second time.
			continue
		if (src, tuple(dests)) in in_place:
			# It lands on itself. Another source may be writing these very files: not read, but -rme has to know them.
			print(f"{src} lands on itself: nothing to copy")
			files, links = get_file_list(src, max_workers=max_workers, exclude=exclude, parallel_file_listing=parallel_file_listing and max_workers != 1)[:2]
			total_file_list.update(files)
			total_sym_links.update(_link_dests(links, src, dests))
			continue
		if dest_image:
			# if the destination is a mounted image, then we use the full path for src and add that to dest.
			# the dest path have the src full src path, we will also recersively copy the dir meta data
			# Gather all parent dirs of src
			srcParentDirs = []
			srcParent = os.path.dirname(os.path.abspath(src))
			while srcParent != '/':
				srcParentDirs.append(srcParent)
				srcParent = os.path.dirname(srcParent)
			srcParentDirs.reverse()
			# create the parent dirs in dest
			#destParentDirs = [ os.path.abspath(dest + srcParentDir + os.path.sep) for srcParentDir in srcParentDirs]
			dir_records += sync_directory_metadata_bulk(srcParentDirs,argDest,src_path='/')[3]
		if isinstance(source, _ListedSource):
			# The directories its path implies that are missing take its sources' mode and owner, so a private one stays
			# private. (With dest_image, above.) Its parents may not exist yet, so nothing to check for being writable.
			if not (dest_image or no_directory_sync or NO_CREATE_DIR or (exclude and is_excluded(src, exclude))):
				dir_records += _sync_implied_parents(source, argDest, synced_parents)
		else:
			# verify dest is writable
			for dest in dests:
				if not os.access(os.path.dirname(os.path.abspath(dest)), os.W_OK):
					print(f"Destination {dest} is not writable, continue with caution.")
		if not batch:
			print('-'*80)
			print(f"Task {taskCtr} of {len(src_paths)}, copying from {src} to {dests}")
		if os.path.islink(src):
			# A copy job of its own, so that it takes its turn against the other sources (_settle_destinations).
			print(f"{src} is a symlink, creating symlink in dests")
			cs.add_copy(src, dests)
		else:
			# if os.path.isfile(src):
			# 	print("Copying single file")
			# 	copy_file(src, dests,full_hash=full_hash,verbose=verbose)
			# 	continue
			if os.path.isdir(src):
				if no_directory_sync:
					print("Skipping directory sync")
					if not NO_CREATE_DIR:
						for dest in dests:
							try:
								_make_dest_directory(src, dest)
							except OSError as e:
								eprint(f'Directory sync error: {src} to {dest}: {e}')
				else:
					cs.add_dir_sync(src, dests)
			if not directory_only:
				cs.add_copy(src, dests)
		if not batch:
			fl, sl, dr = cs.process()
			total_file_list.update(fl)
			total_sym_links.update(sl)
			dir_records += dr
			cs.clear()
			print('-'*80)
	if batch:
		fl, sl, dr = cs.process()
		total_file_list.update(fl)
		total_sym_links.update(sl)
		dir_records += dr
		cs.clear()
		print(f"Processed {len(total_file_list)} files and {len(total_sym_links)} symlinks in total")
		print('-'*80)
	return total_file_list, total_sym_links, dir_records

def validate_dd_source_path(src_path,loop_devices = None):
	# `is None`, not `if not loop_devices`: an empty list is falsy, so the old
	# check rebound the parameter to a fresh local list whenever the caller passed
	# one that was still empty - which is exactly what hpcp() does. The source loop
	# was then appended to a list nobody owned and clean_up() never detached it,
	# leaking one read-only loop device per -dd run. Matches clean_up() below.
	if loop_devices is None:
		loop_devices = []
	dd_src = src_path
	if not dd_src:
		raise RuntimeError("No DD source: DD Source not specified, exiting.")
	if len(dd_src) != 1:
		raise RuntimeError("Too many DD sources: DD Source is not 1, exiting.")
	dd_src = dd_src[0]
	if not os.path.exists(dd_src):
		raise RuntimeError(f"DD source not found: DD Source {dd_src} does not exist, exiting.")
	# check if dd_src is a block device
	if not pathlib.Path(dd_src).resolve().is_block_device():
		# check if dd_src is a file
		if not os.path.isfile(dd_src):
			raise RuntimeError(f"DD source type error: DD Source {dd_src} is not a block device or a file, exiting.")
		# mount as a loop device
		print(f"DD Source {dd_src} is a file, mounting as a loop device")
		dd_src = create_loop_device(dd_src,read_only=True)
		loop_devices.append(dd_src)
	return dd_src

# Bytes reserved on a destination image for GPT's own structures: the primary
# header + partition array at the head (and the 1M alignment before the first
# partition), and the backup header in the final 33 sectors.
_GPT_STRUCTURE_RESERVE = 2 * 1024 * 1024

def create_dd_dest_part_table(dd_src,dd_resize = [],src_path = None, dest_path = None, dest_image_size=0):
	"""Create / resize dest image and write a matching partition table.

	Returns:
		tuple: (partition_infos, delayed_commands, loop_device). On cancel / error setup,
			returns (None, [], None). loop_device is owned by the caller when not None.
	"""
	src_path = src_path if src_path else dd_src
	if not dest_path:
		print("Destination path not specified.")
		return None, [], None
	new = not (os.path.exists(dest_path) or os.path.islink(dest_path))  # (asked before the source is read)
	partition_infos = get_partition_infos(dd_src)
	disk_name = dd_src
	if len(partition_infos) == 1:
		print(f"Source device {dd_src} is not partitioned, exiting.")
		return None, [], None
	# sort the partitions by size
	disk_info = partition_infos.pop(disk_name)
	sorted_partitions = sorted(partition_infos.keys(), key=lambda x: partition_infos[x]['size'])
	# change the partitions sizes if provided
	if dd_resize:
		# dd resize is a list of sizes for each partition, we sort it first
		dd_resize = [format_bytes(size,to_int=True) for size in dd_resize]
		dd_resize = sorted(dd_resize,reverse=True)
		# we resize the partitions according to the dd_resize list, 
		# we use as much info from the dd_resize list as possible, assuming it specifies the sizes of the partitions from the largest to the smallest
		# which means if it specified two sizes, we resize the two largest partitions to the specified sizes
		# largest_partition = sorted_partitions[-2]
		# partition_infos[largest_partition]['size'] = format_bytes(dd_resize,to_int=True)
		for i in range(min(len(dd_resize),len(sorted_partitions))):
			partition_infos[sorted_partitions[-i-1]]['size'] = dd_resize[i]

		# recaclulate the disk size, also include 1M extra for each partition 
	# ...plus room for GPT itself. GPT keeps a primary header and partition array
	# at the start of the disk and a backup copy in the last 33 sectors, and sgdisk
	# refuses to create a partition that would run into either. The per-partition
	# 1M slack above is consumed by the 1M start alignment, so nothing reserved the
	# tail: a single partition spanning its source disk could not be recreated at
	# all ("Could not create partition 1 from ...", sgdisk rc 4). Verified: a lone
	# partition of size S needs S + 2M, where S + 1M fails.
	disk_info['size'] = sum([partition_infos[partition]['size'] for partition in partition_infos]) + 1024*1024*len(partition_infos) + _GPT_STRUCTURE_RESERVE
	disk_info['size'] = _apply_dis_to_dd_image(disk_info['size'], dest_image_size, dest_path)
	partition_infos[disk_name] = disk_info
	sorted_partitions.append(disk_name)

	if new:
		_claim_volume_names(dest_path, 1, 0)
	# if dest_path exists, print a confirmation message
	elif os.path.exists(dest_path):
		inStr = ''
		if sys.stdin.isatty():
			print(f"Warning: Destination path {dest_path} exists.")
			print(f"Source device {src_path} will be copied to {dest_path} with the following partition info:")
			print(partition_infos)
			print(f"All data on {dest_path} will be lost, do you want to continue? (y/n) Default : y")
			inStr = multiCMD.input_with_timeout_and_countdown(60)
		if inStr and not inStr.lower().startswith('y'):
			print("Exiting.")
			return None, [], None
	resize_image(dest_path, partition_infos[disk_name]['size'])
	delayed_commands, loop_device = create_partition_table(dest_path,partition_infos,sorted_partitions)
	print("Image created successfully.")
	return partition_infos, delayed_commands, loop_device

def dd_partition(src_partition_path,dest_partition_path,partition,dd_src,dd_dest):
	# First verify the two partition size is the same
	src_part_info = get_partition_infos(dd_src)
	dest_part_info = get_partition_infos(dd_dest)
	if src_part_info[partition]['size'] > dest_part_info[partition]['size']:
		raise RuntimeError(f"Source partition larger than destination partition: {src_part_info[partition]['size']} > {dest_part_info[partition]['size']}, cannot use DD, exiting.")
	run_command_in_multicmd_with_path_check(['dd','if='+src_partition_path,'of='+dest_partition_path,'bs=1024M'],timeout=0,strict=True)

def _syncfs(path):
	"""Write the filesystem path is on, and no other: syncfs(2), through ctypes (Python has no os.syncfs). os.sync and the sync
	command write every filesystem on the host. No libc, no syncfs in it, or an error is a flush that was not made, which a
	run does without (as a copy with cp does). Not for a move: before Linux 5.8 syncfs reports no write error at all (see
	_fsync_file, which a move uses on each copy)."""
	try:
		import ctypes
		libc = ctypes.CDLL(None, use_errno=True)
		fd = os.open(path, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
		try:
			libc.syncfs(fd)
		finally:
			os.close(fd)
	except (OSError, AttributeError, ImportError):
		pass

# fsync's errors that say the file cannot be written to disk this way at all (some FUSE filesystems), not that it failed:
# the copy goes on without it, as it did before 9.85.
_NO_FSYNC = frozenset(getattr(errno, name) for name in ('EINVAL', 'ENOTSUP', 'EOPNOTSUPP', 'ENOSYS') if hasattr(errno, name))

def _fsync_file(path, base=None, name=None):
	"""Write the data of path, a regular file this run made (a temporary copy about to be renamed over a landing, or a move's
	landing), to disk: renamed unsynced, a power cut can leave the landing empty where the old copy was (XFS does not flush on
	such a rename, and no filesystem orders the data before the rename); and a move's source, removed after an unsynced copy,
	is gone with it. On ext4 and XFS it also commits the transaction that made the file's name, and every earlier one (its
	directories), so no directory is fsynced. Raises OSError when the filesystem fails it, or the file cannot be opened; returns
	when the filesystem cannot fsync at all (_NO_FSYNC). A directory is fsynced as a file is (the directories a move made
	links in: create_sym_links). Anything else returns at once: a FIFO or node made in its place (cp -a of one)
	has no data, and opening a FIFO waits for a writer.

	A file whose mode lets its owner neither read nor write it (a copy of another user's file readable by group or others
	only, mode 0044) cannot be opened as it is: the owner (this run's effective uid) is given read for the open, and the exact
	mode is put back through the descriptor (fchmod) before the fsync, so the file has the wider mode for microseconds, never
	afterwards. Anyone else who cannot open it gets the error. Off POSIX it returns at once. base, name: path is name in base,
	the door's result for its directory (_dest_directory), and every call goes relative to it."""
	if os.name != 'posix':
		return  # Windows' fsync wants a descriptor open for writing, and nothing here has been run there
	at, how = ((path,), {}) if base is None else (_at(base, name), _fd_of(base))
	st = os.lstat(*at, **how)
	directory = stat.S_ISDIR(st.st_mode)
	if not (directory or stat.S_ISREG(st.st_mode)):
		return
	flags = getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
	try:
		fd = os.open(*at, os.O_RDONLY | flags, **how)
	except PermissionError as first:
		try:
			if directory:
				raise first  # a directory opens for reading only
			fd = os.open(*at, os.O_WRONLY | flags, **how)
		except PermissionError:
			if st.st_uid != os.geteuid():
				if directory:
					# Another user's directory this run may not read (a write-only drop box): not this run's to open.
					return
				raise first
			mode = stat.S_IMODE(st.st_mode)
			fd = _open_owner_read(at, how, st, mode, flags, path)
			try:
				os.fchmod(fd, mode)
			except BaseException:
				os.close(fd)
				raise
	try:
		os.fsync(fd)
	except OSError as e:
		if e.errno not in _NO_FSYNC:
			raise
	finally:
		os.close(fd)

def _open_owner_read(at, how, st, mode, flags, path):
	"""A read descriptor of the file at (its lstat st, mode its mode), which its owner (the runner) may not read: owner read is
	added for the open, and taken back here only if the open fails (_fsync_file puts the exact mode back through the
	descriptor). Never through a link put at the name since the lstat: on Linux the name is held by an O_PATH descriptor
	checked against st, and the chmod and the open go through its /proc/self/fd entry (Linux has no lchmod), a file that is not
	st's refused (EEXIST); elsewhere the chmod does not follow a link where it can say so (macOS's lchmod), and the open, with
	O_NOFOLLOW, refuses one. Without both (Linux without /proc) the chmod follows a link, as before 9.90."""
	if _PATH_FDS:
		held = os.open(*at, os.O_PATH | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0), **how)
		try:
			now = os.fstat(held)
			if (now.st_dev, now.st_ino, stat.S_IFMT(now.st_mode)) != (st.st_dev, st.st_ino, stat.S_IFMT(st.st_mode)):
				raise OSError(errno.EEXIST, 'it was replaced since it was looked at', path)
			proc = '/proc/self/fd/%d' % held  # leads to the descriptor's file, and no further
			os.chmod(proc, mode | stat.S_IRUSR)
			try:
				return os.open(proc, os.O_RDONLY | (flags & ~getattr(os, 'O_NOFOLLOW', 0)))
			except BaseException:
				os.chmod(proc, mode)
				raise
		finally:
			os.close(held)
	chmod_how = dict(how, follow_symlinks=False) if os.chmod in os.supports_follow_symlinks else how
	os.chmod(*at, mode | stat.S_IRUSR, **chmod_how)
	try:
		return os.open(*at, os.O_RDONLY | flags, **how)
	except BaseException:
		os.chmod(*at, mode, **chmod_how)
		raise

class _NotOnDisk(Exception):
	"""A move's copy that the filesystem failed to write to disk (_sync_landing): a failed copy, so no source is removed."""

def _sync_landing(dest_path, base=None):
	"""For a move (SYNC_COPIES): the copy at dest_path on disk before its file is reported copied, so no source goes while the
	copy may be only in memory (a power cut then loses both), and a write error the filesystem reports is met here, on the
	descriptor of the copy's own file while its data is still dirty (a writeback error is kept only on the in-memory inode,
	and one evicted under memory pressure takes it along; syncfs before Linux 5.8 reports none). Raises _NotOnDisk, naming the
	landing and why, after removing the regular file there: its content cannot be trusted, and a rerun would take it for the
	finished copy (same size and time). Only the file the copy wrote is removed: the one at the name when the fsync began (one
	lstat right after the copy); a file put at the name since is someone else's. A block device named by -d is not fsynced
	(_fsync_file passes it): a move onto one writes it and keeps every source (213: a landing that is another kind of entry holds
	no source), so nothing can be lost. base: the door's result for the landing's directory (None: its path), every call
	relative to it."""
	target = _landing_path(dest_path)[0]
	base = os.path.dirname(target) if base is None else base
	name = os.path.basename(target)
	try:
		written = os.lstat(*_at(base, name), **_fd_of(base))
	except OSError:
		written = None
	try:
		_fsync_file(target, base, name)
	except OSError as e:
		try:
			now = os.lstat(*_at(base, name), **_fd_of(base))
			if written is not None and stat.S_ISREG(now.st_mode) and (now.st_dev, now.st_ino) == (written.st_dev, written.st_ino):
				os.remove(*_at(base, name), **_fd_of(base))
		except OSError:
			pass
		raise _NotOnDisk(f'{dest_path} cannot be written to disk ({_why(e)})')

def _flush_loop_device(loop_device, sysfs='/sys/block'):
	"""
	Flush what a loop device holds: the device, then the file behind it (from /sys, read while the device is attached),
	so an image's clone is on disk when the run ends. A global sync(2) would also write every other filesystem on the
	host. An OSError is ignored: a flush that cannot be made is what the detach would have gone without.
	"""
	paths = [loop_device]
	try:
		# As bytes: a name that is not valid in the locale is still the name (text mode raises UnicodeDecodeError).
		with open(os.path.join(sysfs, os.path.basename(loop_device), 'loop', 'backing_file'), 'rb') as f:
			paths.append(f.read().rstrip(b'\n'))
	except OSError:
		pass
	for path in paths:
		try:
			fd = os.open(path, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
			try:
				os.fsync(fd)
			finally:
				os.close(fd)
		except OSError:
			pass

def detach_loop_device(loop_device, retries=5, delay=0.5):
	"""Flush a loop device and its backing file, then detach it, with retries for intermittent EBUSY."""
	if not loop_device:
		return True
	losetup = _bin('losetup')
	_flush_loop_device(loop_device)
	for attempt in range(1, retries + 1):
		if not os.path.exists(loop_device):
			print(f"Loop device {loop_device} already gone.")
			return True
		if attempt > 1:
			# Give udev / partition holders a moment to release after a busy failure.
			if 'udevadm' in _binPaths:
				multiCMD.run_commands([[_bin('udevadm'), 'settle', '--timeout=5']], timeout=10, max_threads=1, quiet=True)
			time.sleep(delay * attempt)
		task = multiCMD.run_commands([[losetup, '-d', loop_device]], timeout=COMMAND_TIMEOUT, max_threads=1, quiet=True, return_object=True)[0]
		if task.returncode == 0:
			if attempt > 1:
				print(f"Detached loop device {loop_device} on attempt {attempt}.")
			return True
		err = (task.stderr[-1].strip() if task.stderr else '') or f"return code {task.returncode}"
		eprint(f"Failed to detach {loop_device} (attempt {attempt}/{retries}): {err}")
	eprint(f"Giving up detaching loop device {loop_device}")
	return False

@contextlib.contextmanager
def _cleanup_step(what, message=None):
	"""One step of clean_up, with the line it prints first. What the step raises is said on stderr and the steps after it still
	run: once stdout's reader has quit (`hpcp -dd src dst | head`), a print or a shown command's call raises, and 9.89 to 9.91
	left the loop devices attached. The line has nowhere to go then and is dropped, not the step. A stop does not reach it:
	clean_up only records one (_CLEANING)."""
	if message:
		_print_or_drop(message)
	try:
		yield
	except Exception as e:
		try:
			eprint(f"General Exception: cleanup step ({what}) failed: {e!r}")
		except Exception:
			pass

def clean_up(mount_points: list,loop_devices: list, delayed_commands: list = None):
	"""Unmount mount_points, run delayed_commands, detach loop_devices: every step, each its own try (_cleanup_step). A stop
	in here, the first one too, is recorded and taken as a later stop is (_stop): the cleanup finishes, and then the run ends
	as the signal asked (main's _end_now; a nested run's caller, _check_stop)."""
	global _CLEANING
	outer, _CLEANING = _CLEANING, True
	try:
		_clean_up(mount_points, loop_devices, delayed_commands)
	finally:
		_CLEANING = outer

def _clean_up(mount_points, loop_devices, delayed_commands):
	# clean up loop devices and mount points if we are using a image
	# Every command runs quiet: a shown command's output stops it, and its call raises, once stdout's reader has quit (multiCMD
	# 1.61 to 1.63 at its first line, 1.64 when it prints for over a second). Its failure is still said, on stderr, and what one
	# that did not end 0 printed is shown once it has ended (show_errors: what e2fsck repaired). Each step is its own try
	# (_cleanup_step).
	if delayed_commands is None:
		delayed_commands = []
	# Last mount first. A mount made after a bind of a live filesystem, with its directory on that filesystem, also lands
	# inside the bind's copy in another mount namespace (a PrivateTmp service's). Unmounted first, that bind's copy
	# keeps its child and stays: on Linux 3.10 (EL7) for good, with rmdir failing EBUSY and its device held.
	for mount_point in reversed(list(mount_points)):
		with _cleanup_step(f"unmount {mount_point}", f"Unmounting {mount_point}"):
			run_command_in_multicmd_with_path_check(["umount",mount_point],strict=False,quiet=True,show_errors=True)
			if _is_mount_point(mount_point):
				# Still busy; retry once before leaving it for loop detach retries.
				time.sleep(0.5)
				run_command_in_multicmd_with_path_check(["umount",mount_point],strict=False,quiet=True,show_errors=True)
		with _cleanup_step(f"remove {mount_point}", f"Removing mount point {mount_point}"):
			try:
				_remove_mount_directory(mount_point)
			except OSError as e:
				eprint(f"Failed to remove mount point {mount_point}: {e}")
	mount_points.clear()
	# Fold any delayed losetup --detach into loop_devices so they get flush/retry handling.
	remaining_commands = []
	for cmd in delayed_commands:
		if cmd and len(cmd) >= 3 and cmd[0] == 'losetup' and cmd[1] in ('-d', '--detach'):
			if cmd[2] not in loop_devices:
				loop_devices.append(cmd[2])
		else:
			remaining_commands.append(cmd)
	delayed_commands.clear()
	if remaining_commands:
		# Named: they run unseen, and an e2fsck of a large filesystem takes minutes.
		with _cleanup_step("delayed commands", "Running delayed commands: " + '; '.join(' '.join(map(str, cmd)) for cmd in remaining_commands)):
			# Serial on purpose: write_partition_info queues e2fsck then tune2fs -U
			# as ordered pairs, and a parallel run would let tune2fs race the fsck.
			run_commands_in_multicmd_with_path_check(remaining_commands,strict=False,max_threads=1,quiet=True,show_errors=True)
	for loop_device_dest in list(loop_devices):
		with _cleanup_step(f"detach {loop_device_dest}", f"Removing loop device {loop_device_dest}"):
			detach_loop_device(loop_device_dest)
	loop_devices.clear()

HASH_SIZE = 1<<24

def get_args(args = None):
	parser = argparse.ArgumentParser(description='Copy files from source to destination',
								  epilog=f'Found bins: {list(_binPaths.values())}\n Missing bins: {_binCalled - set(_binPaths.keys())}')
	parser.color = False  # Python 3.14's own colours would be shown as text: _Stdout escapes what a name could put on a terminal
	parser.add_argument('-s', '--single_thread', action='store_true', help='Use serial processing')
	parser.add_argument('-j','-m','-t','--max_workers', type=int, default=None, help='Max workers for parallel processing. Default is 1 * CPU count, and at least 16 for -rm and -rf (a move, or a removal without -d), whose workers wait on their fsyncs. Use negative numbers to indicate {n} * CPU count, 0 means 1/2 CPU count.')
	batch_group = parser.add_mutually_exclusive_group()
	batch_group.add_argument('-b','--batch',action='store_true', help='Batch mode, process all files in one go',default=True)
	batch_group.add_argument('-nb','--no_batch','--sequential',action='store_false', dest='batch', help='Do not use batch mode', default=False)
	parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')
	parser.add_argument('-do', '--directory_only', action='store_true', help='Only copy directory structure')
	parser.add_argument('-nds', '--no_directory_sync', action='store_true', help='Do not sync directory metadata, useful for verfication')
	parser.add_argument('-fh', '--full_hash', action='store_true', help='Checks the full hash of files')
	parser.add_argument('-hs', '--hash_size', type=int, default=1<<16, help='Hash size in bytes, default is 65536. This means hpcp will only check the last 64 KiB (about 1 page in a SSD) of the file.')
	parser.add_argument('-fpj', '--files_per_job', type=int, default=1, help='Base number of files per job, will be adjusted dynamically. Default is 1')
	parser.add_argument('-sfl','-lfl', '--source_file_list', type=str, help='Load source paths from a file, or use "-" to read them from stdin (read by default when no source is given and stdin is not a terminal: find src -type f | hpcp -d out). Each path lands in the destination as given, minus a leading / and any .. (cd src && find . | hpcp -d ../out to leave src out); a listed folder copies recursively. Paths are not expanded and are separated by newlines, or by NUL bytes when the data holds one (find -print0, fd -0); a run that removes (-rm, -rf, -rme) takes each line to the letter, blanks and a carriage return at its end included. If --compare_file_list is specified, it will be used as source for compare')
	parser.add_argument('-fl','-tfl', '--target_file_list', type=str,help='Specify the file_list file to store list of files in src_path to; nothing is copied. If --compare_file_list is specified, it will be used as targets for compare')
	parser.add_argument('-cfl', '--compare_file_list',action='store_true', help='Only compare file list. Use --target_file_list to specify an existing file list or specify the dest_path to compare src_path with. When not using with file_list, will compare hash.')
	parser.add_argument('-dfl', '--diff_file_list', type=str, nargs='?', const="auto",default=None, help="Implies --compare_file_list, specify a file name to store the diff file list to or omit the value to auto-determine.")
	parser.add_argument('-tdfl', '--tar_diff_file_list', action='store_true', help='Generate a tar compatible diff file list. ( update / new files only ) Implies --diff_file_list.')
	parser.add_argument('-nhfl', '--no_hash_file_list', action='store_true', help='Do not append hash to file list')
	parser.add_argument('-rm', '--remove', action='store_true', help='Remove all files and folders specified in src_path (after the copy, with a destination, where .. is refused, as by mv; without one, . and .. are refused, as by rm)')
	parser.add_argument('-rf', '--remove_force', action='store_true', help='Remove without asking: as -rm, without its question. With -rme only its question is skipped and the sources stay; add -rm to remove them too')
	parser.add_argument('-rme', '--remove_extra', action='store_true', help='Remove the files and folders the sources do not copy, below where each directory source lands (all of out/ for src/, out/b for b with -d out/; one directory b with -d out, no slash, is copied as b/ into out/, so all of out); never a source, or what lies in or holds one')
	parser.add_argument('-rwloff','--do_not_remove_files_while_listing', action='store_true', help='With -rm and no destination: list the trees first, then remove the listed files in parallel jobs (default: remove while walking the trees).')
	parser.add_argument('-e', '--exclude', action='append', default=[], help='Leave out of the copy, and keep in a removal, what matches the pattern: a name anywhere in the tree (cache, "*.tmp"), directories only with a slash at its end (cache/), a path from / or, with a . or .. in it (./run/cache), from the working directory; one with no *, ? or [...] by any name that links give it')
	parser.add_argument('-x', '--exclude_file', type=str, help='A file with one pattern for -e on each line. A run that removes does not start without it')
	parser.add_argument('-lt', '--link_tracking', action='store_true', help='Also copy the target of a relative symlink when the destination does not have it, to the same place relative to the link (this can be outside the destination). Default: off, symlinks are copied as they are.')
	parser.add_argument('-nlt', '--no_link_tracking', action='store_true', help='Do not copy the files that symlinks point to (the default). Overrides -lt.')
	parser.add_argument('-V', '--version', action='version', version=f"%(prog)s {version} @ {COMMIT_DATE} with {('XXHash' if xxhash_available else 'Blake2b')}, multiCMD V{multiCMD.version}, and [ {', '.join(_binPaths.keys())} ]; High Performance CoPy (HPC coPy) by pan@zopyr.us")
	parser.add_argument('-pfl', '--parallel_file_listing', action='store_true', help='Use parallel processing for file listing')
	parser.add_argument('src_path', nargs='*', type=str, help='Source Path, taken as it is written: the shell expands patterns and ~, hpcp expands nothing. What follows -- is a path, whatever it begins with')
	parser.add_argument('-si','--src_image',action='append', type=str, help='Source Image, mount the image and copy the files from it.')
	parser.add_argument('-siff','--load_diff_image',action='append', type=str, help='Apply a patch image made by -diff to the target (-d / -di or a single path). Repeat for each -dis volume. Every path the patch touches is checked first; conflicts prompt before being overridden. A disk patch (made with -dd -diff) takes the target disk with -d.')
	parser.add_argument('-d','-C','--dest_path',action='append', type=str, help='Destination Path. Repeat it to spill over: each file goes to one destination, the first with room, not to all of them.')
	parser.add_argument('-rds','--random_dest_selection', action='store_true', help='Randomly select destination path from the list of destination paths instead of the first with room. Can speed up transfer if dests are on different devices. Warning: can cause unable to fit in big files as dests are filled up by smaller files.')
	parser.add_argument('-di','--dest_image', type=str, help='Base name for destination Image, create a image file and copy the files into it.')
	parser.add_argument('-dis','--dest_image_size', type=str, help='Destination Image Size, specify the size of the destination image to split into. Default is 0 (No split). Example: 10TiB or 1G', default='0')
	parser.add_argument('-diff', '--get_diff_image', type=str, nargs='?', const='auto', default=None, help='Generate a patch image that updates the base (-d / -di) to the source (src_path / -si): added and modified files in full plus a change list under .hpcp_diff/. Optionally name the output; default DIFF_<src>_TO_<base>_<time>.img. Honors -dis, -fh, -hs and -e. With -dd, compares whole GPT disks: the new disk as the path and the old disk with -d.')
	parser.add_argument('-fa', '--force_apply', action='store_true', help='With -siff, apply even when the target differs from the state the patch expects. Conflicts are still printed as warnings.')
	parser.add_argument('-dd', '--disk_dump', action='store_true', help='Disk to Disk mirror, use this if you are backuping / deploying an OS from / to a disk. \
					 Require 1 source, can be 1 src_path or 1 -si src_image, require 1 -di dest_image. Note: will only actually use dd if unable to mount / create a partition.')
	parser.add_argument('-ddr', '--dd_resize', action='append', type=str, help='Resize the destination image to the specified size with -dd. Applies to biggest partiton first. Specify multiple -ddr to resize subsequent sized partitions. Example: 100GiB or 200G')
	parser.add_argument('-nfp','--no_fs_param_mirror', action='store_true', help='Do not mirror source filesystem parameters (geometry, features) in -dd mode. Create destination filesystems with mkfs defaults, preserving only label and UUID.')
	parser.add_argument('-L','-rl','--rate_limit', type=str, default=None, help='Approximate a rate limit the copy speed in bytes/second. Example: 10M for 10 MB/s, 1Gi for 1 GiB/s. Default is 0: no rate limit.')
	parser.add_argument('-F','-frl','--file_rate_limit', type=str, default=None, help='Approximate a rate limit the copy speed in files/second. Example: 10K for 10000 files/s, 1Ki for 1024 files/s. Default is 0: no rate limit.')
	parser.add_argument('-tfs','--target_file_system', type=str, default=None, help='Specify the target file system type, as df -T names it (macOS: as statfs does, such as apfs or msdos). A destination of another type, or whose type cannot be read, is left out (exit 227), and the run stops when none is left. Example: ext4, xfs, f2fs, vfat, exfat. Default is None: do not check target file system type.')
	parser.add_argument('-ncd','--no_create_dir', action='store_true', help='Ignore any destination folder that does not already exist. ( Will still copy if dest is a file )')
	parser.add_argument('-co','--content_only', action='store_true', help='Content-only copy: do not sync mode, owner, or timestamps on files or directories. A destination file with other hard links is replaced, not written through. A FIFO, socket or device node is made as cp -a makes it, never read. Still create missing destination directories using filesystem-default permissions (so parent ACL/setgid/setuid inherit).')
	parser.add_argument('-wb', '--write_beside', '--write-beside', action='store_true', help='Write every rewrite to a new file beside the old one, write it to disk and rename it over the old one once whole: a source that fails, a full disk or a stop leave the old copy as it was. The file gets a new inode (a per-file Lustre or GPFS layout, chattr flags and a project id are not kept; NFS readers holding it open may get ESTALE). Needs a new name in the file\'s directory and room for a second copy: without either the old copy stays (exit 190). By default a rewrite is written in place, and only a file with other names, one that cannot be opened for writing, a FIFO, device or link, and in a root run the copy of a source with a set-ID bit or a file capability, goes beside.')
	parser.add_argument('-rbw', '--read_before_write', '--read-before-write', action='store_true', help='Before a file at the destination is written in place, read its source to the end: a source that fails on read leaves the old copy as it is (exit 190). Costs a second read of each rewritten file. Does nothing with -wb, which writes nothing in place.')
	parser.add_argument('-ctl','--command_timeout_limit', type=int, default=0, help='Set the command timeout limit in seconds for external commands ( ex. cp / dd ). Default is 0: no timeout.')
	parser.add_argument('-enes','--exit_not_enough_space', action='store_true', help='Skip a source whose copy does not fit the destinations\' free space, counting only what the copy will write (files already there and the same are not counted, a rewrite only what it adds); the run exits 228. Without it, a copy that may not fit is tried, with a warning on ext2/3/4, XFS and tmpfs (a compressing filesystem can fit more than its free space).')
	# What follows '--' is a source path, whatever it begins with. Taken off here: parse_intermixed_args reads those words as options
	# after all in Python 3.7 to 3.11, and in the first releases of 3.12 and 3.13.
	args = list(sys.argv[1:] if args is None else args)
	end = args.index('--') if '--' in args else len(args)
	args, paths = args[:end], args[end + 1:]
	try:
		args = parser.parse_intermixed_args(args)
	except Exception:
		# Python 3.6 has no parse_intermixed_args: parse_known_args leaves over the sources that follow an option, and an option
		# it does not know, which is an error as it is with the others.
		args, unknown = parser.parse_known_args(args)
		options = [word for word in unknown if word.startswith('-') and word != '-']
		if options:
			parser.error(f"unrecognized arguments: {' '.join(options)}")
		args.src_path = args.src_path + unknown
	args.src_path = args.src_path + paths
	#print(f'Arguments: {vars(args)}')
	defualt_args_dict = vars(parser.parse_args([]))
	# format a long format argument of what the user supplied and echo it back
	startArgs = [f'> {sys.argv[0]}']
	for values in args.src_path:
		startArgs.append(f'\'{values}\'')
	for argumentName, value in vars(args).items():
		if value != defualt_args_dict[argumentName]:
			if argumentName == 'src_path':
				continue
			if isinstance(value, list):
				# skip positional arguments
				for v in value:
					startArgs.append(f'--{argumentName}=\'{v}\'')
			else:
				startArgs.append(f'--{argumentName}=\'{value}\'')
	print(' '.join(startArgs))
	return args

#%% ---- Main Function ----
def hpcp(src_path, dest_paths = [], single_thread = False, max_workers = None,
			verbose = False, directory_only = False,no_directory_sync = False, full_hash = False, files_per_job = 1, target_file_list = "",
			compare_file_list = False, diff_file_list = None, tar_diff_file_list = False, remove = False,remove_force = False, remove_extra = False, parallel_file_listing = False,
			exclude=None,exclude_file = None,dest_image = None,dest_image_size = '0', no_link_tracking = False,link_tracking = False,src_image = None,dd = False,dd_resize = 0,
			batch = False, append_hash_to_file_list = True, hash_size = ..., source_file_list = None, random_destination_selection = False, 
			bytes_rate_limit = None, files_rate_limit = None,target_file_system = None, no_create_dir = False, content_only = False, command_timeout_limit = 0,
			exit_not_enough_space = False,do_not_remove_files_while_listing = False,no_fs_param_mirror = False,
			get_diff_image = None, load_diff_image = None, force_apply = False, write_beside = False, read_before_write = False):
	# Before anything opens a file (main() has done it already; a program that calls hpcp() has not).
	_hold_standard_descriptors()
	# First of all, before any state or destination is touched: the sizes are read once (_read_size), and one that cannot be
	# read ends the run as a usage error (241). From here on each is a whole number, or None when unset.
	(bytes_rate_limit, files_rate_limit, dest_image_size, dd_resize), notes, bad = _read_sizes(bytes_rate_limit, files_rate_limit, dest_image_size, dd_resize)
	src_path, dest_paths = _path_words(src_path), _path_words(dest_paths)
	# An empty word (a script's unset variable) names no destination, and what the run did without one is not what was meant; nor is
	# what a removal takes where its list, or its -x file, is empty. An empty -e is no exclude, as in 10.05.
	named = [('-d', dest_paths), ('-di', [dest_image]), ('-diff', [get_diff_image])]
	if remove or remove_force or remove_extra:
		named += [('-sfl', [source_file_list]), ('-x', [exclude_file])]
	bad += [f'{option} is empty (an unset variable?)' for option, words in named if '' in words]
	if remove_extra and target_file_list:
		if dest_paths or dest_image:
			bad.append('-fl with -rme copies nothing and removes from the source what the stored list does not name, so it takes no '
				'destination (to mirror, leave -fl out)')
	elif remove_extra and (remove or remove_force) and not (dest_paths or dest_image or dd):
		# With -rm every word is a source, the last one too; with -rf nothing asks before a last word, or the working directory where
		# there is one source, is cleaned.
		bad.append('-rme with -rf or -rm takes its destination with -d ("hpcp src/ -d out/ -rme -rf" mirrors src/ without asking; '
			'"hpcp src/ -d out/ -rm -rme -rf" also removes src/)')
	if bad:
		eprint(f"Invalid arguments: {'; '.join(bad)}; nothing is copied or removed")
		return get_rc_from_error()
	as_written = ("Note: the destination {} is taken as it is written, and nothing has that name yet (hpcp expands no '~' or "
		'pattern in it; a shell does, in an unquoted word of its own)')
	notes += [as_written.format(path) for path in dest_paths + _path_words(dest_image) if _expandable(path) and not os.path.lexists(path)]
	for note in notes:
		# not eprint: a note is no error
		print(note, file=sys.stderr)
	global HASH_SIZE
	global RANDOM_DESTINATION_SELECTION
	global BYTES_RATE_LIMIT
	global FILES_RATE_LIMIT
	global COMMAND_TIMEOUT
	global NO_CREATE_DIR
	global NO_DIRECTORY_SYNC
	global CONTENT_ONLY
	global WRITE_BESIDE
	global READ_FIRST
	global MIRROR_FS_PARAMS
	global REMOVE_FILES_WHILE_LISTING
	NO_CREATE_DIR = no_create_dir
	NO_DIRECTORY_SYNC = no_directory_sync
	CONTENT_ONLY = content_only
	WRITE_BESIDE = write_beside
	READ_FIRST = read_before_write
	MIRROR_FS_PARAMS = not no_fs_param_mirror
	# -rf answers the questions. By itself it removes the sources too, as -rm; with -rme, whose question it answers, -rm says so.
	remove = remove or remove_force and not remove_extra
	if max_workers is None:
		# A move's worker waits on each file's fsync before its next copy: at least 16 workers keep the disk busy (the 9.85
		# review's -j 16 on 2- and 4-vCPU VMs: 2,000 files of 4 KiB in about half the time of -j 2 or 4). The fsyncs in flight are
		# the disk's need, not the CPUs': on 32 CPUs and a fast disk, 4 a CPU (128 workers) made a 2,000-file move 20% (3.14) to
		# 45% (3.6) slower than 32, and 3.6 to 3.8 start every worker of a pool at once (a 100-file move: 0.60 s against 0.32 s).
		max_workers = max(16, multiprocessing.cpu_count()) if remove else multiprocessing.cpu_count()
	if random_destination_selection:
		RANDOM_DESTINATION_SELECTION = True
		print("Random destination selection enabled.")
	else:
		RANDOM_DESTINATION_SELECTION = False
	if bytes_rate_limit is not None:
		BYTES_RATE_LIMIT = bytes_rate_limit
	if files_rate_limit is not None:
		FILES_RATE_LIMIT = files_rate_limit
	if hash_size != ...:
		try:
			HASH_SIZE = int(hash_size)
		except TypeError:
			print(f"Invalid hash size {hash_size}, using default hash size {HASH_SIZE}")
	if HASH_SIZE < 0:
		HASH_SIZE = 0
	if HASH_SIZE == 0:
		print("Warning: Hash size set to 0, will not check file content for skipping.")
	dest_image_size = dest_image_size or 0
	COMMAND_TIMEOUT = command_timeout_limit if command_timeout_limit > 0 else 0
	REMOVE_FILES_WHILE_LISTING = not do_not_remove_files_while_listing
	print('-'*80)
	global _STDIN_HELD_LIST
	_STDIN_HELD_LIST = False
	src_paths = []
	src_image_roots = []
	mount_points = []
	loop_devices = []
	delayed_commands = []
	src_str = ''
	programStartTime = time.monotonic()
	exclude_errors = len(ERRORS)
	exclude = format_exclude(exclude,exclude_file)
	if len(ERRORS) > exclude_errors and (remove or remove_extra):
		# What the file was to keep is not known.
		eprint(f'Remove skipped: nothing is copied or removed without the exclude file {exclude_file}')
		return get_rc_from_error()
	if max_workers == 0:
		max_workers = round(0.5 * multiprocessing.cpu_count())
	elif max_workers < 0:
		max_workers = round(- max_workers * multiprocessing.cpu_count())
	# This run's space-warning slots (_space_warning); a nested run (-dd) has its own, and gives the outer one its back. Made
	# with the stops blocked in the process that runs main(), as the pools' are (_pool): its lock is the run's first SemLock,
	# and under forkserver or spawn Python 3.6 and 3.7 start their semaphore tracker for it with nothing blocked, where an
	# early Ctrl-C printed the tracker's traceback (3.8's resource tracker blocks them itself). The tracker keeps them blocked.
	global _SPACE_WARNED, _CLEANING
	mask = _block_stops() if os.getpid() == _MAIN_PID else None
	try:
		share = _space_share() if os.name == 'posix' else None
	finally:
		_restore_stops(mask)
	outer_space, _SPACE_WARNED = _SPACE_WARNED, share
	try:
		if get_diff_image or load_diff_image or force_apply:
			if os.name == 'nt':
				raise RuntimeError("Platform error: patch images are not supported on Windows, exiting")
			get_diff_image, src_path = _validate_diff_args(get_diff_image, load_diff_image, force_apply, src_path, src_image,
				dest_paths, dest_image, dd=dd, remove=remove, remove_extra=remove_extra, target_file_list=target_file_list,
				compare_file_list=compare_file_list, diff_file_list=diff_file_list, tar_diff_file_list=tar_diff_file_list,
				content_only=content_only)
			workers = 1 if single_thread else max_workers
			if load_diff_image:
				process_load_diff_image(load_diff_image, src_path, dest_paths, dest_image, mount_points, loop_devices,
					force=force_apply, max_workers=workers, verbose=verbose, dd=dd)
				raise _Finished("Exiting after applying patch image.")
			if dd:
				process_get_disk_diff_image(src_path, dest_paths, get_diff_image, mount_points, loop_devices,
					exclude=exclude, full_hash=full_hash, dest_image_size=dest_image_size, max_workers=workers,
					parallel_file_listing=parallel_file_listing, verbose=verbose)
				raise _Finished("Exiting after generating disk patch image.")
			process_get_diff_image(src_path, src_image, dest_paths, dest_image, get_diff_image, mount_points, loop_devices,
				exclude=exclude, full_hash=full_hash, dest_image_size=dest_image_size, max_workers=workers,
				parallel_file_listing=parallel_file_listing, verbose=verbose)
			raise _Finished("Exiting after generating patch image.")
		if dd:
			if os.name == 'nt':
				raise RuntimeError("Platform error: dd mode is not supported on Windows, exiting")
			# check if running as root
			if os.geteuid() != 0:
				eprint("Permission warning: dd mode likely requires root privileges, please expect errors. Continuing in 5 seconds...")
				time.sleep(5)
			print("dd mode enabled, performing Disk Dump Copy. Setting up the target ...")
			if dest_paths:
				if len(dest_paths) > 1:
					print("Destination path is not 1, taking the first destination path as image file.")
				dest_path = dest_paths[0]
			else:
				dest_path = dest_image
			src_path = src_path if src_path else src_image

			if dest_image_size:
				print(f"Applying dest_image_size {format_bytes(dest_image_size)}B to -dd destination image.")
			if link_tracking and not no_link_tracking:
				# Each partition is copied on its own: a tracked target could lie outside it (or outside the disk).
				print("Note: -lt is ignored with -dd: each partition's symlinks are copied as they are.", file=sys.stderr)
				
			if not dest_path and src_path:
				eprint(f"Destination path not specified, using {src_path[-1]} as destination")
				dest_path = src_path[-1]
				del src_path[-1]

			# check write permission on dest_path
			if not os.access(os.path.dirname(os.path.abspath(dest_path)), os.W_OK):
				print(f"Destination path {dest_path} is not writable, continuing with high probability of failure.")
			dd_src = validate_dd_source_path(src_path,loop_devices = loop_devices)
			_refuse_dd_destination(src_path[0], dest_path)
			partition_infos, delayed_commands, dest_loop = create_dd_dest_part_table(dd_src,dd_resize=dd_resize,src_path=src_path, dest_path=dest_path, dest_image_size=dest_image_size)
			if not partition_infos:
				raise RuntimeError("Copy partition info error: Failed to create destination partition table, exiting.")
			
			# Reuse the loop created while writing the partition table; do not attach the same image twice.
			if dest_loop:
				dd_dest = dest_loop
				if dest_loop not in loop_devices:
					loop_devices.append(dest_loop)
					print(f"Reusing loop device {dest_loop} for DD destination {dest_path}")
			else:
				dd_dest = dest_path
				# check if dd_dest is a block device
				if not pathlib.Path(dd_dest).resolve().is_block_device():
					# check if dd_dest is a file
					if os.path.isfile(dd_dest):
						print(f"DD Destination {dd_dest} is a file, mounting as a loop device")
						dd_dest = create_loop_device(dd_dest)
						loop_devices.append(dd_dest)
			
			_ = partition_infos.pop(dd_src)
			# need to check if partion info is empty and fix partition table if necessary
			src_partition_paths = get_partitions(dd_src)
			dest_partition_paths = get_partitions(dd_dest)
			for partition in partition_infos:
				print(f"Copying partition {partition} from {dd_src} to {dd_dest}")
				# mount both the src and dest to a temporary folder
				src_mount_point = _mount_directory(mount_points)
				dest_mount_point = _mount_directory(mount_points)
				src_partition_path, dest_partition_path = _partition_node(src_partition_paths, partition), _partition_node(dest_partition_paths, partition)
				if not (src_partition_path and dest_partition_path):
					raise RuntimeError(f"Partition not found error: no device for partition {partition} of {dd_dest if src_partition_path else dd_src}")
				print(f"Mounting {src_partition_path} at {src_mount_point}")
				run_command_in_multicmd_with_path_check(_dd_source_mount_command(src_partition_path, src_mount_point))
				# check if the mount is successful
				if not any(os.scandir(src_mount_point)) and not os.path.ismount(src_mount_point) and is_device(src_partition_path):
					# if the source is a device and currently mounted, try to find the current mount point, then try to bind mount it
					src_partition_mount_path, _ = _live_mount(_device_number(src_partition_path), _mountinfo_entries(), src_partition_path)
					if src_partition_mount_path:
						eprint(f"Error mounting {src_partition_path}, trying to use bind mount {src_partition_mount_path}")
						# try to bind mount
						run_command_in_multicmd_with_path_check(['mount','--bind',src_partition_mount_path,src_mount_point],strict=False)
				if not any(os.scandir(src_mount_point)) and not os.path.ismount(src_mount_point):
					eprint(f"Error mounting {src_partition_path}, using dd for copying.")
					dd_partition(src_partition_path,dest_partition_path,partition,dd_src,dd_dest)
					continue
				print(f"Mounting {dest_partition_path} at {dest_mount_point}")
				run_command_in_multicmd_with_path_check(_rw_mount_command(dest_partition_path, dest_mount_point),strict=False)
				# check if the mount is successful
				if not any(os.scandir(dest_mount_point)) and not os.path.ismount(dest_mount_point) and is_device(dest_partition_path):
					dest_partition_mount_path, _ = _live_mount(_device_number(dest_partition_path), _mountinfo_entries(), dest_partition_path)
					if dest_partition_mount_path:
						eprint(f"Error mounting {dest_partition_path}, trying to use bind mount {dest_partition_mount_path}")
						# try to bind mount
						run_command_in_multicmd_with_path_check(['mount','--bind',dest_partition_mount_path,dest_mount_point],strict=False)
				if not any(os.scandir(dest_mount_point)) and not os.path.ismount(dest_mount_point):
					eprint(f"Error mounting {dest_partition_path}, using dd for copying.")
					dd_partition(src_partition_path,dest_partition_path,partition,dd_src,dd_dest)
					continue
				# copy the partition files
				print(f"Copying partition {partition} files from {src_mount_point} to {dest_mount_point}")
				# The nested run judges (and clears) ERRORS: give it a clean list, so only this partition's copy decides
				# copy_rc, and put this run's own errors back afterwards.
				outer_errors = ERRORS[:]
				ERRORS.clear()
				try:
					copy_rc = hpcp([src_mount_point], dest_paths = [dest_mount_point], single_thread=single_thread, max_workers=max_workers,
						verbose=verbose, directory_only=directory_only,no_directory_sync=no_directory_sync,full_hash=full_hash, 
						files_per_job=files_per_job, parallel_file_listing=parallel_file_listing,exclude=exclude,no_link_tracking = True,
						batch=batch,append_hash_to_file_list = append_hash_to_file_list, hash_size = hash_size, source_file_list = source_file_list,
						random_destination_selection = random_destination_selection, bytes_rate_limit = bytes_rate_limit, files_rate_limit = files_rate_limit,
						target_file_system = target_file_system, no_create_dir = no_create_dir, content_only = content_only, command_timeout_limit = command_timeout_limit,
						exit_not_enough_space = exit_not_enough_space, write_beside = write_beside, read_before_write = read_before_write)
				finally:
					ERRORS[:0] = outer_errors
				# A stop that landed in the nested run's cleanup was only recorded (_CLEANING) and the run returned 0: act on it
				# here, before the next partition's mounts, or a partition that cannot be mounted is copied whole (9.93 raised
				# out of the nested cleanup at once).
				_check_stop()
				if _STOPPED_PID == os.getpid() == _MAIN_PID:
					# One the nested run acted on (its 130): this run ends by it too, before its return code is read as a failed
					# partition (9.93 to 9.96: 'Partition copy error ... 130', exit 181).
					raise KeyboardInterrupt
				if copy_rc:
					raise RuntimeError(f"Partition copy error: Copying partition {partition} failed with return code {copy_rc}.")
			# sort the output partitions
			#run_command_in_multicmd_with_path_check(f"sgdisk --sort {dest_path}")
			print(f"Done disk dumping {src_path} to {dest_path}.")
			raise _Finished("Exiting after dd mode.")
			
		# set max_workers to 61 on windows
		if os.name == 'nt':
			if dest_image or src_image:
				raise RuntimeError("Platform error: Destination / Source as a image is currently not supported on Windows, exiting")
			max_workers = min(max_workers,61)
			if max_workers == 61:
				eprint("Max workers set to 61 on Windows")
				eprint("This is because Windows has a limit of 64 threads per process and we need 3 threads for the main process")
				print("See https://bugs.python.org/issue26903")

		# if not dest_path:
		#     dest_path = src_path.pop()
		unmounted = []
		if src_image:
			if os.geteuid() != 0:
				eprint("Warning: Source image mount may require root privileges, please expect errors. continuing in 5 seconds...")
				time.sleep(5)
			src_str = mount_src_image(_path_words(src_image),src_paths,mount_points,loop_devices,unmounted)
			src_image_roots = list(src_paths)
		source_errors = len(ERRORS)

		if tar_diff_file_list and not diff_file_list:
			diff_file_list = 'auto'  # (a list for tar is one of the differences: -tdfl says so by itself)
		as_named = remove or remove_extra
		if source_file_list:
			src_paths.extend(load_source_list(source_file_list, as_named))
		elif not src_path and not sys.stdin.isatty():
			print("Reading source file list from stdin...")
			src_paths.extend(load_source_list('-', as_named))
		# A list that could not be read: what it names nobody can tell from an extra at the destination (-rme). An image: unmounted, above.
		unread_sources = sum(map(_is_failure, ERRORS[source_errors:]))
		named, held_back = _named_sources(src_path, not target_file_list)
		src_paths.extend(named)
		# A source that is not there stops -rme, and a move as a file that failed to copy does: see copy_failures.
		absent = []  # those that an exclude names, too: -rme keeps their copies, as the copy of an excluded source that is there
		missing_sources = verify_src_path(src_paths, exclude, absent) + unmounted
		if remove and not (target_file_list or compare_file_list or diff_file_list):
			move, given = bool(dest_paths or dest_image), len(src_paths)
			src_paths[:] = _without_dot_names(src_paths, move)
			if move:
				# What a source that is left out holds would look extra to -rme, as what an unread list names.
				unread_sources += given - len(src_paths)
		src_paths[:] = _without_covered_sources(src_paths)
		# Names the -dfl file, so only then (a list would make a name of every entry).
		if not src_str and diff_file_list == 'auto':
			src_str = 'source_list' if _has_listed(src_paths) else "-".join([os.path.basename(src) for src in src_paths])

		if target_file_list:
			src_paths[:] = [_as_the_kernel_reads(src) for src in src_paths]
			exclude = _by_every_name(exclude, src_paths)
			store_file_list(target_file_list,src_paths,single_thread=single_thread, max_workers=max_workers,verbose=verbose, 
							files_per_job=files_per_job,compare_file_list=compare_file_list, remove_extra=remove_extra,
							parallel_file_listing=parallel_file_listing,exclude=exclude,diff_file_list=diff_file_list,tar_diff_file_list=tar_diff_file_list,src_str = src_str,
							append_hash=append_hash_to_file_list,full_hash=full_hash,remove_force=remove_force,
							unread=unread_sources + sum(not isinstance(src, _ListedSource) for src in missing_sources))
			raise _Finished("Exiting after the -fl run.")
		
		# if dest_image:
		# 	dest , target_mount_point = get_dest_from_image(dest_image,mount_points,loop_devices)
		# 	dest_str = dest_image
		# else:
		# 	dest = get_dest_from_path(dest_path,src_paths,src_path,can_be_none=remove)
		# 	dest_str = dest

		dests, dest_folder_name, target_mount_point = get_dests(dest_paths,dest_image,mount_points,loop_devices,src_paths,src_path,can_be_none = remove,
			read_only = bool(compare_file_list or diff_file_list))
		if (held_back is not None and not dest_paths and _expandable(held_back)
				and any(os.path.abspath(dest) == os.path.abspath(held_back) for dest in dests)):
			print(as_written.format(held_back), file=sys.stderr)
		if held_back is not None and all(os.path.abspath(dest) != os.path.abspath(held_back) for dest in dests):
			# At the prompt the operator gave another destination: the last word was a source all along.
			found, missing = _present_sources([held_back], exclude, absent)
			src_paths.extend(found)
			missing_sources.extend(missing)
		src_paths[:] = [_as_the_kernel_reads(src) for src in src_paths]
		if not (src_image_roots and (compare_file_list or diff_file_list)):
			# (An image's files are compared by their paths in it, to which this host's links say nothing: _rooted_excludes.)
			exclude = _by_every_name(exclude, src_paths + dests)
		# A -di image, and what it is mounted on where that lies in a source, is no part of what its run reads.
		own_image = [dest_image] + _mount_directories([target_mount_point]) if dest_image else []

		if compare_file_list or diff_file_list:
			if own_image:
				src_paths[:], exclude, _ = _without_own_image(src_paths, own_image, exclude)
			if diff_file_list == 'auto':
				if not src_str:
					src_str = '-'.join([os.path.basename(os.path.realpath(src)) for src in src_paths])
				diff_file_list = _own_list_name(src_str, dest_folder_name, tar_diff_file_list)
			process_compare_file_list(src_paths, dests, max_workers=max_workers,parallel_file_listing=parallel_file_listing,
							exclude=exclude,dest_image=dest_image,diff_file_list=diff_file_list,tar_diff_file_list=tar_diff_file_list,append_hash=append_hash_to_file_list,full_hash=full_hash,src_image_roots=src_image_roots)
			raise _Finished("Exiting after comparing file list.")

		# Nothing below names a path through the working directory: sources and destinations are resolved, and one that needed
		# it has already failed. Python 3.14 starts its workers through os.getcwd(), so a removed one would stop the first pool.
		try:
			os.getcwd()
		except FileNotFoundError:
			os.chdir(os.sep)
		dests = [_where_open(dest) for dest in dests]
		# A move: the top directory of each -d path the run will make (the loop below makes one ending in a separator; the copy
		# makes the rest), looked for before anything is made. Its parent holds the new name, which only that parent's fsync
		# commits on vfat: _sync_moved_directories fsyncs it and every directory from the top down to the destination.
		made_tops = [top for top in (_first_missing(dest) for dest in dests if dest and dest != ...) if top] if remove and not dest_image else []

		dests_to_remove = []
		for dest in dests:
			try:
				if dest and dest != ... :
					if target_file_system:
						# Asked before a missing destination is made: of its nearest existing parent, where it would be made.
						destfs, why = _fs_type(dest)
						if not destfs:
							eprint(f"Destination fs type mismatch: Expected {target_file_system}, but the type of {dest} cannot be read ({why}), ignoring {dest}.")
							dests_to_remove.append(dest)
							continue
						if destfs.lower() != target_file_system.lower():
							eprint(f"Destination fs type mismatch: Expected {target_file_system}, got {destfs}, ignoring {dest}.")
							dests_to_remove.append(dest)
							continue
					if dest.endswith(os.path.sep) and (not (os.path.exists(dest) or os.path.ismount(dest))):
						if no_create_dir:
							eprint(f"Destination path does not exist: {dest} does not exist, skipping as --no_create_dir is specified, ignoring {dest}.")
							dests_to_remove.append(dest)
						else:
							_makedirs(dest, exist_ok=True)
			except FileExistsError:
				# Something is at the name that isdir did not take for a directory: a file, a FIFO or a link to no directory is
				# left to the copy, which names it; the hint is for a name that cannot be looked at (a dead mount).
				try:
					there = os.lstat(dest.rstrip(os.sep) or dest)
				except OSError:
					there = None
				if there is None or stat.S_ISDIR(there.st_mode):
					eprint(f"Destination path {dest} may be a mounted dir, known issue with os.path.exists\nContinuing without creating dest folder...")
			except OSError as e:
				# A destination that cannot be made (no permission, a read-only or full filesystem, a file in its path, a name the
				# filesystem refuses such as 'x.' on exFAT mounted iocharset=cp1251): that destination is out, and the rest go on.
				eprint(f"Directory sync error: cannot make {dest} ({e.strerror}), ignoring it")
				dests_to_remove.append(dest)
		if dests and dests_to_remove == dests:
			raise RuntimeError("No valid destination: Exiting due to no valid destination paths.")
		for dest in dests_to_remove:
			dests.remove(dest)
		if not dests:
			if dest_image and target_mount_point:
				# A -di image that does not exist yet: create it, with -rm too (a move into a new image).
				dests = create_image(dest_image,target_mount_point,loop_devices,src_paths,mount_points,max_workers=max_workers,parallel_file_listing=parallel_file_listing,exclude=exclude,dest_image_size = dest_image_size)
				own_image = [_split_dest_image_name(dest_image, index) for index in range(len(dests))] + _mount_directories(dests)
			elif dest_paths:
				# Destinations were asked for and none is usable: with -rm, going on
				# would delete the sources without copying them.
				raise RuntimeError(f"No valid destination: none of {dest_paths} gives a destination; nothing copied"
					f"{', sources not removed' if remove else ''}")
			elif remove:
				dests = ...
			else:
				dests = create_image(dest_image,target_mount_point,loop_devices,src_paths,mount_points,max_workers=max_workers,parallel_file_listing=parallel_file_listing,exclude=exclude,dest_image_size = dest_image_size)

		copy_failures, declined = [], None
		if dests != ...:
			copy_exclude = own_exclude = exclude
			places = _RealPlaces()
			# Decided before the entries inside a destination go: what is left of the sources is still a list's.
			listed = _has_listed(src_paths)
			holding = left_out = None
			# -rme never removes a source: the ones left in place inside a destination too (_source_guard).
			named_sources = list(src_paths)
			if _CP_SKIPS_SOCKETS:
				# A socket the operator named: noted and left out, as one met in a tree is on every platform.
				src_paths[:] = [src for src in src_paths if not _skipped_socket(src)]
				if not src_paths:
					print('Nothing to copy: every source is a socket')
					return get_rc_from_error()
			if own_image:
				src_paths[:], own_exclude, held = _without_own_image(src_paths, own_image, exclude)
				copy_exclude = own_exclude
				if not src_paths:
					print(f'Nothing to copy: the only source is the image {dest_image} itself')
					return get_rc_from_error()
				if held:
					print(f'Left out {dest_image}: an image is not copied into itself')
			if listed or not dest_image:
				src_paths[:], skipped, holding, left_out = _inside_destinations(src_paths, dests, places)
				if skipped:
					print(f"Skipped {skipped} list entries inside the destination {', '.join(dests)}: not copied or moved")
				if left_out:
					print(f"Left out {', '.join(left_out)}: a source that is the destination, or a link to it, is not copied or moved")
				if holding:
					copy_exclude = _exclude_roots(copy_exclude, holding)
					print(f"A source holds the destination ({', '.join(sorted(holding))}): the destination is left out of its copy")
				if not src_paths:
					print('Nothing to copy: every source lies inside the destination')
					return get_rc_from_error()
			# The remove gate below judges the errors recorded from here on. A listing cached earlier (create_image's size
			# scan, or a library caller's) would not record its errors again: list afresh.
			_get_file_list_cache.clear()
			# What each source is before the copy reads it: a move removes nothing below a source replaced since.
			source_ids = _source_identities(src_paths)
			# -rme cleans the destinations the copy writes: pinned now, checked before -rme (_checked_destination_roots).
			pinned_dest_roots = _destination_roots(dests) if remove_extra else None
			copy_error_start = len(ERRORS)
			# What the operator named is followed and written through, as cp follows its destination; below it nothing is.
			global NAMED_DESTS, RUN_ID, NAMED_IDS, SYNC_COPIES
			NAMED_DESTS, RUN_ID = frozenset(os.path.abspath(dest) for dest in dests), uuid.uuid4().hex
			# Each named destination that is a directory now is pinned, as named: a process that opens it later and finds it
			# leading elsewhere writes nothing there (_dest_directory).
			NAMED_IDS = _named_ids(NAMED_DESTS)
			SYNC_COPIES = bool(remove)
			# Refuses a clash before anything is copied or removed.
			dropped, replaced, in_place = _settle_destinations(src_paths, dests, dest_image, directory_only, copy_exclude, 1 if single_thread else max_workers,
				parallel_file_listing, remove=remove, places=places)
			# Between the steps of a run, a stop not acted on yet is (_check_stop): one recorded inside a pool, or one whose
			# KeyboardInterrupt Python dropped. Nothing after it runs: no copy, no -rme, no removal.
			_check_stop()
			if replaced:
				print(f"Merged directories: {replaced} file(s) replaced by a later source")
			if link_tracking and not no_link_tracking and os.name == 'posix' and os.geteuid() == 0:
				print("Note: -lt as root copies the targets of other users' links too, to wherever those links say, outside of the destination as well",
					file=sys.stderr)
			total_file_list, total_sym_links, dir_records = process_copy(src_paths, dests, single_thread=single_thread, max_workers=max_workers,
																			verbose=verbose, directory_only=directory_only,no_directory_sync=no_directory_sync,
																			full_hash=full_hash, files_per_job=files_per_job, parallel_file_listing=parallel_file_listing,
																			exclude=copy_exclude,dest_image=dest_image,batch = batch,exit_not_enough_space = exit_not_enough_space,dropped = dropped,in_place = in_place)
			_check_stop()
			if verbose:
				# sort file list and sym links
				for file in natural_sort(total_file_list):
					print(f"Copied File: {file}")
				for link in total_sym_links:
					print(f"Link: {link} -> {total_sym_links[link]}")
			# A move's link directories: a link has no data to fsync, and is made after every file, so no file's fsync commits it.
			link_dirs = set() if SYNC_COPIES else None
			link_targets = create_sym_links(total_sym_links,exclude=own_exclude,link_tracking=link_tracking and not no_link_tracking,link_dirs=link_dirs,
				dir_records=None if no_directory_sync or NO_CREATE_DIR else dir_records)
			_check_stop()
			if not remove:
				# The move's backstop, at the end of a copy: two sources that landed in one file, where the destination took their
				# names for one and no check on names could say so (an 8.3 alias, a legacy name read as UTF-8). The landing is left
				# as it is: it holds one source whole, or after two cps wrote it at once (a parallel copy) a mix of both; the other content
				# has no name of its own there. A move asks before removing.
				# A file whose copy failed has said so: at none of its landings it says nothing more, and a clash is not said
				# to follow a copy of it.
				failed = {error.source for error in ERRORS[copy_error_start:] if isinstance(error, _CopyFailure)}
				for path, why in sorted(_not_held(_Joined(total_file_list, total_sym_links), src_paths, dests, bool(dest_image),
						1 if single_thread else max_workers, move=False).items()):
					if path not in failed:
						eprint(f'Destination clash: copied {path}, but {why}')
					elif not why.startswith('it is at none of its landings'):
						eprint(f'Destination clash: {path} failed to copy, and {why}')
				_check_stop()
			# A copy that reported errors is incomplete: removing the sources (a move) would lose what was not copied,
			# and an unlisted source subtree would make its destination counterpart look extra.
			copy_failures = [error for error in ERRORS[copy_error_start:] if _is_failure(error)]
			# A list entry that is gone has nothing to lose, and a list can be older than the tree: the rest of a move goes on.
			copy_failures += [src for src in missing_sources if not isinstance(src, _ListedSource)]
			extra_failures = len(copy_failures) + sum(isinstance(src, _ListedSource) for src in missing_sources) + unread_sources
			if remove_extra and extra_failures:
				eprint(f'Remove skipped: not removing extra files from {dests}: the copy reported {extra_failures} error(s); '
					'fix them (or exclude those paths with -e) and re-run')
			elif remove_extra and (holding or left_out):
				# What it left out of its copy lies in the destination, and looks extra there.
				print('-rme checked nothing: a source is or holds the destination, so all that is in it belongs to that source. '
					'To mirror a directory, name a destination outside it')
			elif remove_extra and not _directory_sources(_src_to_dest_map(src_paths, dests, bool(dest_image))):
				# Only a directory can say what is extra below it: a named file, a link or a list of files says nothing of the rest.
				if listed:
					print('-rme checked nothing: the list names no directories, and only below those can a list judge extras. '
						'To mirror a directory, list the directory itself: printf "src\\n" | hpcp -d out -rme')
				else:
					print('-rme checked nothing: every source is a named file or a link, which says nothing of what else belongs in the destination. '
						'To mirror a directory, name it: hpcp src/ -d out -rme')
			elif remove_extra:
				print('-'*80)
				dest_roots = _checked_destination_roots(_without_excluded_destinations(dests, exclude), pinned_dest_roots)
				# The directories the copy covers, from its listings, before remove_extra_files clears them.
				covered = _covered_directories(src_paths, dests, bool(dest_image), exclude, max_workers, parallel_file_listing)
				try:
					if directory_only:
						# No file was copied: which of the destination's is extra, this run cannot say.
						print('-rme with -do removes extra directories only')
					else:
						remove_extra_files(total_file_list, dests,max_workers,verbose,files_per_job,single_thread,exclude=exclude,parallel_file_listing=parallel_file_listing,src_paths=src_paths + absent,sym_links=total_sym_links,
							dest_image=bool(dest_image),keep=link_targets,dest_roots=dest_roots,listed=listed,named=named_sources,remove_force=remove_force)
					print('-'*80)
					print("Removing extra directories...")
					remove_extra_dirs(src_paths + absent, dests,exclude=exclude,dest_image=bool(dest_image),keep=link_targets,dest_roots=dest_roots,named=named_sources,covered=covered)
				except _Declined as e:
					declined = e  # the copy is made all the same, and its directories are finished below before the run ends by it
			# Each synced directory's times, exact mode and flags, once what goes in it is in: its files, its links and -rme's
			# removals (ran or skipped); in a move, each fsynced through the same descriptor, and then every other directory the
			# move wrote into. Before a move's removal, which a directory either could not set or write to disk stops, as a
			# failed copy does (9.86 counted a directory it could not set the same way).
			_check_stop()
			finish_start = len(ERRORS)
			finish_directories(dir_records, 1 if single_thread else max_workers, sync=SYNC_COPIES)
			if SYNC_COPIES:
				_check_stop()
				synced = _sync_moved_directories(total_file_list, link_dirs, src_paths, dests, bool(dest_image), dir_records,
					1 if single_thread else max_workers, made_tops)
				_check_stop()
				_flush_drives(total_file_list, set(synced).union(os.path.abspath(record[1]) for record in dir_records), src_paths,
					dests, bool(dest_image))
			copy_failures += [error for error in ERRORS[finish_start:] if _is_failure(error)]
			_check_stop()
			print('-'*80)
			if len(src_paths) > 1:
				print("Overall Summary:")
				print(f"Number of files / links: {len(total_file_list)}")
				print(f"Number of links: {len(total_sym_links)}")
				print(f"Total time taken: {time.monotonic()-programStartTime:0.4f} seconds")
		try:
			if declined:
				raise declined
			if remove and copy_failures:
				eprint(f'Remove skipped: not removing {_sources_text(src_paths)}: the copy reported {len(copy_failures)} error(s); '
					'fix them (or exclude those paths with -e) and re-run')
			elif remove and dests != ... and replaced:
				# Removing the earlier directory would destroy the only copy of each file the later one replaced.
				# -rme ran before this, and never removes a source (_source_guard).
				eprint(f"Remove skipped: not removing {_sources_text(src_paths)}: {replaced} file(s) in merged directories "
					'were replaced by a later source, and the earlier source holds their only copy; every source stays')
			elif remove and dests != ...:
				# A move: only what the copy listed goes (see remove_moved_sources). Each copy was written to disk by its worker
				# (_sync_landing), and one that could not be is a copy failure, which stopped this branch above.
				_check_stop()
				remove_moved_sources(src_paths, total_file_list, total_sym_links, single_thread=single_thread, max_workers=max_workers,
							verbose=verbose, files_per_job=files_per_job, remove_force=remove_force, exclude=exclude, root_ids=source_ids,
							dests=dests, dest_image=bool(dest_image))
			elif remove:
				_check_stop()
				process_remove(src_paths,single_thread=single_thread, max_workers=max_workers,verbose=verbose,
							files_per_job=files_per_job, remove_force=remove_force,exclude=exclude,batch=batch,parallel_file_listing=parallel_file_listing)
		finally:
			if SYNC_COPIES:
				# A non-root move's directories whose exact mode takes their owner's search (0607): set after the removal step
				# that looked below them, once that step is reached (a stop or an error in it, a removal skipped for the copy's
				# errors; not a stop between the finish above and this try): a rerun
				# over such a directory gives it owner search where it walks below it (_owner_search), and its finish sets the
				# exact mode again (where it sets one: not under -nds or -co).
				_finish_late(dir_records)
	except KeyboardInterrupt:
		# The stop is acted on: later checks (_check_stop) change nothing.
		global _STOP_ACTED
		_STOP_ACTED = True
		eprint("Keyboard Interrupt: Signal received, cleaning up and exiting.")
	except BrokenProcessPool as e:
		# A pool worker died (the kernel's out-of-memory kill) with no job left to fail, and the next submit met the broken pool: a
		# RuntimeError of Python's own.
		eprint(f'Copy process crashed: {e}')
	except _Finished as e:
		eprint(e)
	except RuntimeError as e:
		# hpcp's own name what failed before a ':', and eprint records those only. Python's (a RecursionError, "can't start new
		# thread") have none.
		eprint(e if ':' in str(e) else f"Runtime Error: {str(e) or 'Exception raised during processing, exiting.'}")
	except Exception as e:
		# also print the traceback line number
		import traceback
		track = traceback.format_exc()
		eprint(f"General Exception: {e} \n{track}")
	finally:
		# From here a stop is only recorded until the cleanup is done (clean_up), as in it: one landing between this line and
		# clean_up's start skipped the cleanup (9.93 to 9.96), and mounts or loop devices of an image run could stay.
		outer_cleaning, _CLEANING = _CLEANING, True
		try:
			NAMED_DESTS, RUN_ID, NAMED_IDS, SYNC_COPIES = frozenset(), None, {}, False
			# what the door held for the run (_dest_directory): its workers' went with them
			_close_cursors()
			_SPACE_WARNED = outer_space
			clean_up(mount_points,loop_devices,delayed_commands)
		finally:
			_CLEANING = outer_cleaning
		get_partition_details.cache_clear()
		get_partition_infos.cache_clear()
		hash_file.cache_clear()
		_get_file_list_cache.clear()
	_repeat_space_warnings()
	return get_rc_from_error()
		
def hpcp_gui():
	import tkinter as tk
	from tkinter import filedialog, messagebox
	global root
	root = tk.Tk()
	root.title("High Performance CoPy")

	src_entry = tk.Entry(root)
	src_entry.grid(row=0, column=1)
	tk.Label(root, text="Source path").grid(row=0)

	src_browse_button = tk.Button(root, text="Browse", command=lambda: src_entry.insert(0, filedialog.askdirectory()))
	src_browse_button.grid(row=0, column=2)

	dest_entry = tk.Entry(root)
	dest_entry.grid(row=1, column=1)
	tk.Label(root, text="Destination path").grid(row=1)

	dest_browse_button = tk.Button(root, text="Browse", command=lambda: dest_entry.insert(0, filedialog.askdirectory()))
	dest_browse_button.grid(row=1, column=2)

	var_max_workers = tk.IntVar(value=multiprocessing.cpu_count())
	tk.Entry(root, textvariable=var_max_workers).grid(row=2, column=1)
	tk.Label(root, text="Max Workers").grid(row=2)

	var_single_thread = tk.BooleanVar()
	tk.Checkbutton(root, text="Single Thread", variable=var_single_thread).grid(row=3, column=0)

	var_parallel_file_listing = tk.BooleanVar()
	tk.Checkbutton(root, text="Parallel File Listing", variable=var_parallel_file_listing).grid(row=3, column=1)

	var_directory_only = tk.BooleanVar()
	tk.Checkbutton(root, text="Directory Only", variable=var_directory_only).grid(row=4, column=0)

	var_full_hash = tk.BooleanVar()
	tk.Checkbutton(root, text="Full Hash", variable=var_full_hash).grid(row=4, column=1)

	var_compare_file_list = tk.BooleanVar()
	tk.Checkbutton(root, text="Compare File List", variable=var_compare_file_list).grid(row=5, column=0)

	var_verbose = tk.BooleanVar()
	tk.Checkbutton(root, text="Verbose", variable=var_verbose).grid(row=5, column=1)

	var_files_per_job = tk.IntVar(value=1)
	tk.Entry(root, textvariable=var_files_per_job).grid(row=6, column=1)
	tk.Label(root, text="Files per Job").grid(row=6)

	var_file_list = tk.StringVar()
	# file list
	tk.Label(root, text="Save / Load File List .txt",).grid(row=7, column=0, sticky='w')
	tk.Entry(root, textvariable=var_file_list).grid(row=7, column=1)
	tk.Button(root, text="Browse", command=lambda: var_file_list.set(filedialog.askopenfilename(filetypes=(("Text Files", "*.txt"),("All Files", "*.*"))))).grid(row=7, column=2)



	var_remove = tk.BooleanVar()
	tk.Checkbutton(root, text="Delete Mode", variable=var_remove).grid(row=8, column=0)

	var_remove_extra = tk.BooleanVar()
	tk.Checkbutton(root, text="Delete Extra In Dest", variable=var_remove_extra).grid(row=8, column=1)





	def run_hpcp():
		try:
			root.withdraw()
			print(f"Source path: {src_entry.get()}")
			print(f"Destination path: {dest_entry.get()}")
			# we print out any arguments that are not default
			if var_single_thread.get():
				print(f"Single Thread: {var_single_thread.get()}")
			if var_max_workers.get() != multiprocessing.cpu_count():
				print(f"Max Workers: {var_max_workers.get()}")
			if var_verbose.get():
				print(f"Verbose: {var_verbose.get()}")
			if var_directory_only.get():
				print(f"Directory Only: {var_directory_only.get()}")
			if var_full_hash.get():
				print(f"Full Hash: {var_full_hash.get()}")
			if var_files_per_job.get() != 1:
				print(f"Files per Job: {var_files_per_job.get()}")
			if var_file_list.get():
				print(f"File List .txt: {var_file_list.get()}")
			if var_compare_file_list.get():
				print(f"Compare File List: {var_compare_file_list.get()}")
			if var_remove.get():
				print(f"Remove: {var_remove.get()}")
			if var_remove_extra.get():
				print(f"Remove Extra: {var_remove_extra.get()}")
			if var_parallel_file_listing.get(): 
				print(f"Parallel File Listing: {var_parallel_file_listing.get()}")

			# dest_paths is a list: a bare str would be taken one character per destination.
			dest = dest_entry.get()
			hpcp([src_entry.get()], [dest] if dest else [], single_thread=var_single_thread.get(), max_workers=var_max_workers.get(),
				verbose=var_verbose.get(), directory_only=var_directory_only.get(), full_hash=var_full_hash.get(), files_per_job=var_files_per_job.get(),
				target_file_list=var_file_list.get(), compare_file_list=var_compare_file_list.get(), remove=var_remove.get(), remove_extra=var_remove_extra.get(),
				parallel_file_listing=var_parallel_file_listing.get())
			# messagebox.showinfo("Success", "File copy completed successfully")
			root.deiconify()
		except Exception as e:
			messagebox.showerror("Error", str(e))

	tk.Button(root, text="Start Copy", command=run_hpcp).grid(row=13)
	root.mainloop()

#%% ---- CLI ----
# The stdout and stderr _escape_unencodable_stdout replaced: kept, since collected they would close their buffers.
_STRICT_STDOUT = None
_STRICT_STDERR = None

# What _Stdout leaves of _CONTROLS: the backspaces and carriage returns of the tools hpcp shows and of its own frames, and multiCMD's
# clear-to-the-end-of-the-line.
_STREAM_CONTROLS = re.compile('(?!\x1b\\[K)[\x00-\x07\x0b\x0c\x0e-\x1f\x7f-\x9f]')

class _Stdout(io.TextIOWrapper):
	"""hpcp's stdout (_escape_unencodable_stdout): what the encoding cannot show is escaped, and so are the control characters of a
	name (_controls_shown, _STREAM_CONTROLS). A stdout that cannot be written
	ends nothing: the first write or flush that fails (a reader that left, hpcp ... | head -1; a full disk under > log) points
	stdout's descriptor (and stderr's, where it is the same file) at os.devnull (the descriptor the process keeps, _devnull: 10.00
	opened one there, and a process at its descriptor limit could not, so the write raised), and the run goes on to its end and
	its own exit status, its output dropped from there; a failure other than a closed pipe says so first, on stderr. 9.95's -rm
	then exited 120 (the interpreter's last flush failed), and a copy 70 with a traceback (a pool's start flushes stdout); 9.97
	still so on a full disk. A non-blocking stdout that is full for a moment (EAGAIN: O_NONBLOCK set by a program that shares the open file,
	and a reader that is late) is no failure: the descriptor is made blocking, as a stdout is by default (bash does so for a
	non-blocking stdin it reads its commands from), and the write goes on where the buffer stopped taking it (9.98 dropped the output there). flush:
	'line', a terminal's flush at each line end, made here and not by the wrapper, whose flush failing after its write took the
	whole text would read as a write that took none of it; 'write', after every write (an unbuffered stdout, -u)."""
	def __init__(self, buffer, flush=None, **options):
		super().__init__(buffer, line_buffering=False, write_through=True, **options)
		self._flush = flush

	def write(self, text):
		# (_line_start's clears a frame's line.)
		start = '\033[2K\r' if text.startswith('\033[2K\r') else ''
		text = start + _controls_shown(text[len(start):], _STREAM_CONTROLS)
		try:
			count = super().write(text)
		except BlockingIOError as e:
			# The wrapper has let go of the text, and the buffer holds its first characters_written bytes: the rest follows them.
			rest = text.replace('\n', os.linesep).encode(self.encoding, self.errors)[e.characters_written:]
			self._when_blocking(e, functools.partial(self.buffer.write, rest))
			count = len(text)
		except OSError as e:
			self._reader_gone(e)
			return super().write(text)
		if self._flush == 'write' or (self._flush == 'line' and ('\n' in text or '\r' in text)):
			self.flush()
		return count

	def flush(self):
		try:
			super().flush()
		except BlockingIOError as e:
			# The buffer keeps what it could not write.
			self._when_blocking(e, super().flush)
		except OSError as e:
			self._reader_gone(e)
			super().flush()

	def _when_blocking(self, error, then):
		"""After error (EAGAIN): the descriptor made blocking, and then() run, which waits for room. Where either fails (no
		os.set_blocking: Windows before Python 3.12; the reader leaves while it waits), _reader_gone answers: stdout's output is
		dropped from here, stderr's goes to stdout's file (or os.devnull), where then() is run again (_reader_gone returns true)."""
		try:
			if not hasattr(os, 'set_blocking'):
				raise error
			os.set_blocking(self.fileno(), True)
			then()
		except OSError as e:
			if self._reader_gone(e):
				then()

	def _reader_gone(self, error):
		# Descriptor 2 only where there is a sys.stderr: with none (2>&-) it is os.devnull or, in a program that calls hpcp(), a
		# file of its own, which gets no note and is not pointed elsewhere.
		has_stderr = sys.stderr is not None
		if has_stderr and not isinstance(error, BrokenPipeError):
			with contextlib.suppress(OSError):
				_write_whole(2, f'hpcp: cannot write to stdout ({error.strerror or error}): its output is dropped from here on\n'.encode(
					errors='backslashreplace'))
		try:
			fd, devnull = self.fileno(), _devnull()
		except (OSError, ValueError):
			return
		with contextlib.suppress(OSError):
			out, err = os.fstat(fd), os.fstat(2)
			if has_stderr and (out.st_dev, out.st_ino) == (err.st_dev, err.st_ino):
				os.dup2(devnull, 2)
		with contextlib.suppress(OSError):
			os.dup2(devnull, fd)

class _Stderr(_Stdout):
	"""hpcp's stderr (_escape_unencodable_stdout): a non-blocking stderr that is full for a moment waits for room, as _Stdout
	(9.99 took its EAGAIN for a stderr that cannot be written: the line went to stdout, a run that ended before its
	reader caught up ended 120, and under -u the line was lost). A stderr that cannot be written (a reader that left; a full disk under 2> log) ends nothing either, and has its
	own answer (_stderr_gone, which _say meets too): one note on stdout, and descriptor 2 pointed at stdout's file, where what
	failed is written again, and whatever writes to stderr after it (an error line, a warning, a traceback, the last flush).
	Where stdout is the same file, or cannot be written either, descriptor 2 goes to os.devnull; with no stdout at all (>&-) or
	a stand-in for it (no descriptor), too, and the note goes to the stand-in where there is one. Nothing is raised, and the
	stream keeps nothing that the last flush could fail on. 9.99 and this version's first build left each line to _error_line,
	which put it on stdout behind 'Error: Cannot print to stderr', while the interpreter's last flush failed on what the stream's
	buffer still held (the run ended 120, 9.99 under -u 190), and a warning's print raised, ending a run before its copy."""
	def _reader_gone(self, error):
		_stderr_gone(self.fileno(), error)
		return True

def _rewrapped(stream, kind):
	"""stream through a new wrapper of kind (_Stdout, _Stderr) over the same buffer (an unbuffered stream's raw file behind a
	buffer of its own), with its flushes; None where stream is no genuine TextIOWrapper (a tee or logging proxy in its place
	is left alone: it would be bypassed) or cannot be wrapped."""
	if type(stream) is not io.TextIOWrapper:
		return None
	try:
		stream.flush()
		buffer = stream.buffer
		raw = isinstance(buffer, io.RawIOBase)
		if raw:
			# Unbuffered (python -u, PYTHONUNBUFFERED): a raw file, whose short count or None for a pipe that is full the wrapper
			# ignores, losing the rest without a word (9.98 too). Through a buffer here, flushed after every write.
			buffer = io.BufferedWriter(buffer)
		return kind(buffer, 'write' if raw else 'line' if stream.line_buffering else None, encoding=stream.encoding,
			errors='backslashreplace')
	except (AttributeError, ValueError, OSError):
		return None

def _escape_unencodable_stdout():
	"""Paths with bytes that are not UTF-8 arrive surrogate-escaped; under a UTF-8 locale stdout is strict, and one
	print of such a name would end the run partway. Show them escaped instead (stderr already does). The same for
	anything else the encoding cannot show: Python 3.6's stdout in the C locale is ASCII with surrogateescape, and the
	progress bar's first block character ended the copy. The same buffer through a new wrapper (_Stdout, _rewrapped), which holds
	no text of its own, and outlives a reader that leaves (its output is dropped from there); stderr's through one too
	(_Stderr), so that a non-blocking stdout or stderr that is full for a moment waits for room, and a stderr that cannot be
	written goes on at stdout's file (_stderr_gone), whoever writes to it: error lines, warnings, a traceback, the interpreter's
	last flush; _say, which writes descriptor 2 itself, meets it with the same function. Where a stream is hpcp's, the
	os.devnull a stream that cannot be written is pointed at is opened now, while a descriptor is free (_devnull)."""
	global _STRICT_STDOUT, _STRICT_STDERR
	stdout = _rewrapped(sys.stdout, _Stdout)
	if stdout is not None:
		_STRICT_STDOUT, sys.stdout = sys.stdout, stdout
	stderr = _rewrapped(sys.stderr, _Stderr)
	if stderr is not None:
		_STRICT_STDERR, sys.stderr = sys.stderr, stderr
	if isinstance(sys.stdout, _Stdout) or isinstance(sys.stderr, _Stdout):
		with contextlib.suppress(OSError):
			_devnull()

def _end_now(rc):
	"""End a run that was stopped, or that left a pool behind (_ABANDONED), without the interpreter's exit: that joins Python's
	pool threads, and one may be stuck for good (on a lock a killed worker held, on a result it half sent, on an lstat of a
	dead NFS mount). hpcp registers no atexit handler of its own. Of multiprocessing's exit work, what leaves something
	behind is done here: its named semaphores (forkserver and spawn; else the resource tracker removes them and warns about
	each) and its temporary directory (a fork server's socket). SIGTERM and SIGHUP end by their signal, Ctrl-C with 130, a
	pool left without a stop with rc."""
	# Each on its own (_flush): with stdout closed (>&-) 10.00 skipped stderr's, and os._exit dropped what its buffer held.
	_flush(sys.stdout, sys.stderr)
	with contextlib.suppress(Exception):
		# multiCMD's exit hook, which os._exit skips: a command of this process still running is stopped, as at exit (its
		# approved limitations leave one 'running until kill_all() or the program's exit stops it').
		multiCMD.kill_all()
	with contextlib.suppress(Exception):
		# The finalizers of exit priority 0: the semaphores' unlink. Not a queue's close (10): a pool's manager thread may be
		# closing that queue itself (from 3.9 it is told to end at the pool's exit), and the two raced to close one pipe (EBADF,
		# a traceback from the queue's feeder thread: 6 of 389 stops with a stuck worker on 3.14, 0 of 240 without the close).
		# os._exit closes every descriptor anyway.
		registry = multiprocessing.util._finalizer_registry
		for key in sorted((key for key in list(registry) if key[0] == 0), reverse=True):
			finalizer = registry.get(key)
			if finalizer is not None:
				finalizer()
	with contextlib.suppress(Exception):
		tempdir = multiprocessing.current_process()._config.get('tempdir')
		if tempdir:
			shutil.rmtree(tempdir, ignore_errors=True)
	if _STOPPED is not None and _STOPPED != getattr(signal, 'SIGINT', None):
		# Cleaned up: end by the signal, as 9.84 died by it, so timeout, a shell and systemd see what they sent.
		_end_by(_STOPPED)
	os._exit(ERROR_TO_RETURNCODE_TABLE['Keyboard Interrupt'] if _STOPPED is not None else rc)

def _hold_standard_descriptors():
	"""Each of descriptors 0, 1 and 2 that is closed (<&-, >&-, 2>&-) pointed at os.devnull, called first in main() and in hpcp():
	a file hpcp opened would take such a number, and a stop's line (_say writes straight to descriptor 2) would go into it
	(a copy's destination file, a pool's pipe, a disk patch's target), and a file at 1 or 2 handed to cp (/proc/self/fd/N,
	/dev/fd/N) is cp's own stdout or stderr there, so the copy goes into a pipe and the file stays empty. Inheritable, so a
	process hpcp starts that execs (a forkserver or spawn pool worker, the resource tracker) starts with os.devnull at them
	and nothing takes the numbers there (closed, multiprocessing's start-up and the first file did: wrong copies on Python 3.6
	and 3.7); cp is given its own descriptors by multiCMD. sys.stdin, sys.stdout and sys.stderr, which Python made None for the
	closed ones, stay None in this process, so every closed-stream path is as before. In order, so each open takes the number
	it is for. A program that calls hpcp() keeps os.devnull at its free standard descriptors, and its children inherit them. A
	number the program's own file took before hpcp() is not held: _say and _Stdout._reader_gone write to descriptor 2 only
	where sys.stderr is not None. Where os.devnull cannot be opened the descriptors stay closed."""
	with contextlib.suppress(OSError):
		for fd in (0, 1, 2):
			try:
				os.fstat(fd)
			except OSError:
				os.set_inheritable(os.open(os.devnull, os.O_RDWR), True)

def main():
	global RANDOM_DESTINATION_SELECTION, _MAIN_PID
	# A stop runs Ctrl-C's cleanup here too: a serial run copies in this process, and hpcp() cleans up mounts in a finally.
	# Installed first: a stop while the arguments are read ends the run quietly, as the signal asked (below).
	_MAIN_PID = os.getpid()
	rtnCode = 0
	try:
		# First, before anything opens a file. A stop landing in it raises Python's own KeyboardInterrupt, caught below.
		_hold_standard_descriptors()
		if hasattr(signal, 'SIGCHLD'):
			# A parent that ignores it hands that on, and the kernel then drops the exit status of every command: a cp that failed counted as
			# one that copied, so a copy onto a full disk left cut files and ended 0.
			signal.signal(signal.SIGCHLD, signal.SIG_DFL)
		# In the try: a stop landing while the later stops go in raises from the first one's handler (_stop), inside
		# signal.signal, and ends the run quietly as any stop before hpcp() does.
		_install_stops()
		_escape_unencodable_stdout()
		args = get_args()
		# after get_args: -h and -V print only what they are asked for
		_warn_bad_overrides()
		# we run gui if the current platform is windows and src_path is not specified
		if os.name == 'nt' and len(args.src_path) == 0:
			hpcp_gui()
			return
		_register_worker_start()
		_fork_without_tempdir()
		_helpers_leave_cwd_out()
		rtnCode = hpcp(args.src_path, dest_paths = args.dest_path, single_thread = args.single_thread, max_workers = args.max_workers, verbose = args.verbose,
			 directory_only =  args.directory_only, no_directory_sync = args.no_directory_sync,full_hash = args.full_hash, files_per_job = args.files_per_job,
			 target_file_list = args.target_file_list, compare_file_list = args.compare_file_list , diff_file_list = args.diff_file_list, tar_diff_file_list = args.tar_diff_file_list,remove = args.remove, remove_force =args.remove_force,
			 remove_extra = args.remove_extra, parallel_file_listing = args.parallel_file_listing,exclude = args.exclude,exclude_file = args.exclude_file,
			 dest_image = args.dest_image,dest_image_size=args.dest_image_size,no_link_tracking = args.no_link_tracking,link_tracking = args.link_tracking,src_image = args.src_image,dd=args.disk_dump,
			 dd_resize=args.dd_resize,batch=args.batch,append_hash_to_file_list=not args.no_hash_file_list, hash_size=args.hash_size,source_file_list=args.source_file_list,
			 random_destination_selection = args.random_dest_selection,bytes_rate_limit = args.rate_limit,files_rate_limit = args.file_rate_limit,
			 target_file_system = args.target_file_system, no_create_dir = args.no_create_dir, content_only = args.content_only, command_timeout_limit = args.command_timeout_limit,
			 exit_not_enough_space = args.exit_not_enough_space,do_not_remove_files_while_listing = args.do_not_remove_files_while_listing,
			 no_fs_param_mirror = args.no_fs_param_mirror, get_diff_image = args.get_diff_image,
			 load_diff_image = args.load_diff_image, force_apply = args.force_apply, write_beside = args.write_beside,
			 read_before_write = args.read_before_write)
	except KeyboardInterrupt:
		# A stop before hpcp() took it (the arguments, hpcp()'s first lines): nothing was started, nothing to clean up.
		rtnCode = ERROR_TO_RETURNCODE_TABLE['Keyboard Interrupt']
	if _STOPPED is not None:
		# A worker forked after the stop was passed on (a stop while the pool was starting) ends too.
		_pass_stop_on(_STOPPED)
	if _STOPPED is not None or _ABANDONED:
		_end_now(rtnCode)
	if rtnCode:
		exit(rtnCode)
		

if __name__ == '__main__':
	main()
