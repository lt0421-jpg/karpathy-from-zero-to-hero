import torch
import torch.nn as nn
import torch.nn.functional as F
import regex as re
import tiktoken
import os,json


"""先准备一个统计函数，一个合并操作函数"""
def get_stats(ids):
    counts = {}
    for pair in zip(ids,ids[1:]):
        counts[pair] = counts.get(pair,0) + 1
    return counts

def merge(ids,pair,idx):
    newids = []
    i = 0
    while i<len(ids):
        if i<len(ids)-1 and ids[i]==pair[0] and ids[i+1]==pair[1]:
            newids.append(idx)
            i+=2
        else:
            newids.append(ids[i])
            i+=1
    return newids

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

ids = list(text.encode("utf-8"))
vocab = {i:bytes([i]) for i in ids}
merges = {}


"""开始训练"""
num_merges = 1000
for i in range(num_merges):
    stats = get_stats(ids)
    
    if not stats:
        break

    pair = max(stats,key=stats.get)
    idx = 256+i
    ids = merge(ids,pair,idx)

    merges[pair] = idx
    vocab[idx] = vocab[pair[0]] + vocab[pair[1]]


"""定义一下token id编码和解码函数"""
#stats  [(id1,id2)]          所有的相邻元组
#merges [(id1,id2) -->(id3)] 记录合并过程
#vocab  [id --> b'string']   token字典表
#text   原始文本
#ids    编码后的文本
#candidate --encode [合成的id3 -->(id1,id2)] (id1,id2)是所有stats中找到的所有 在merges中有点 即可以合并的
def decode(ids):
    tokens = b"".join(vocab[idx] for idx in ids)
    text = tokens.decode("utf-8",errors="replace")
    return text

def encode(text):
    ids = list(text.encode("utf-8"))

    while len(ids) >= 2:
        stats = get_stats(ids)
        candidates = [(merges[pair],pair) for pair in stats if pair in merges]
        
        if not candidates:   #合并不了了
            break

        _,pair = min(candidates)   #pair = cndidate 最小元素第二个值 比较元组，先比较第一个元素(优先合并靠前的)

        ids = merge(ids,pair,merges[pair])

    return ids



"""测试"""
original = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price.
Is't a verdict?

All:
No more talking on't; let it be done: away, away!

Second Citizen:
One word, good citizens.

First Citizen:
We are accounted poor citizens, the patricians good.
What authority surfeits on would relieve us: if they
would yield us but the superfluity, while it were
wholesome, we might guess they relieved us humanely;
but they think we are too dear: the leanness that
afflicts us, the object of our misery, is as an
inventory to particularise their abundance; our
sufferance is a gain to them Let us revenge this with
our pikes, ere we become rakes: for the gods know I
speak this in hunger for bread, not in thirst for revenge.

Second Citizen:
Would you proceed especially against Caius Marcius?"""
encoded = encode(original)
decoded = decode(encoded)
print("原始文本:", original)
print("Token IDs:", encoded)
print("解码结果:", decoded)
print(vocab)




"""result(when num_merge = 1000):"""
"""
Token IDs: 
[726, 1178, 267, 984, 655, 538, 606, 99, 1027, 719, 102, 333, 368, 261, 525, 690, 854, 278, 65, 275, 969, 112, 574, 261, 
854, 994, 1178, 267, 1034, 420, 808, 449, 403, 118, 340, 330, 728, 283, 404, 256, 773, 399, 355, 109, 559, 353, 65, 275, 267, 82, 
280, 403, 118, 424, 370, 449, 403, 118, 424, 994, 1178, 267, 70, 299, 296, 261, 534, 500, 32, 67, 97, 105, 505, 786, 531, 505, 279,
 294, 105, 760, 32, 270, 101, 328, 699, 987, 515, 321, 278, 65, 275, 267, 851, 500, 39, 392, 538, 500, 536, 994, 1178, 267, 1076,
505, 107, 387, 475, 503, 119, 840, 308, 357, 99, 867, 973, 617, 431, 367, 335, 364, 331, 73, 115, 1147, 573, 396, 404, 504, 353, 65, 275, 862, 269, 667, 116, 1179, 373, 274, 536, 375, 610, 342, 388, 100, 841, 58, 293, 119, 611, 721, 437, 463, 83, 951,178, 267, 1045, 256, 516, 346, 563, 99, 1000, 115, 994, 1178, 267, 851, 420, 870, 845, 905, 460, 268, 359, 1000, 377, 295, 112, 319, 335, 531, 266, 259, 103, 1180, 331, 571, 97, 117, 257, 268, 1071, 115, 333, 102, 101, 316, 259, 274, 288, 393, 309, 1018, 301, 441, 541, 415, 468, 602, 734, 121, 105, 101, 337, 505, 486, 1120, 421, 263, 1066, 117, 316, 350, 382, 1126, 342, 119,263, 394, 382, 403, 280, 292, 302, 538, 109, 717, 952, 506, 669, 309, 306, 763, 340, 505, 104, 117, 444, 401, 121, 329, 486,669, 908, 756, 420, 1001, 100, 314, 58, 304, 321, 266, 995, 985, 10, 934, 102, 306, 504, 259, 117, 377, 295, 111, 98, 106, 813,258, 338, 323, 287, 320, 263, 350, 279, 354, 266, 10, 264, 118, 362, 268, 265, 283, 718, 116, 595, 465, 272, 1019, 730, 293,
......
98, 347, 100, 266, 364, 375, 323, 10, 489, 1181, 263, 1131, 279, 97, 405, 408, 399, 636, 32, 1076, 505, 309, 470, 819,
476, 356, 10, 323, 367, 105, 107, 670, 344, 538, 369, 809, 330, 107, 280, 541, 1184, 103, 652, 259, 500, 400, 10, 854,477, 264,
 290, 347, 103, 322, 300, 297, 390, 346, 327, 264, 273, 629, 619, 309, 470, 103, 438, 83, 951, 1178, 267, 87, 393, 281, 367, 343, 
 99, 1027, 280, 987, 531, 493, 265, 799, 310, 67, 97, 105, 505, 786, 531, 441, 63]

 
 token表
{70: b'F', 105: b'i', 114: b'r', 115: b's', 116: b't', 32: b' ', 67: b'C', 122: b'z', 101: b'e', 110: b'n', 58: b':', 10: b'\n', 
66: b'B', 102: b'f', 111: b'o', 119: b'w', 112: b'p', 99: b'c', 100: b'd', 97: b'a', 121: b'y', 117: b'u', 104: b'h', 44: b',',
109: b'm', 107: b'k', 46: b'.', 65: b'A', 108: b'l', 83: b'S', 89: b'Y', 118: b'v', 63: b'?', 82: b'R', 77: b'M', 87: b'W', 39: b"'",
76: b'L', 73: b'I', 78: b'N', 103: b'g', 59: b';', 98: b'b', 33: b'!', 79: b'O', 106: b'j', 86: b'V', 45: b'-', 84: b'T', 72: b'H',
69: b'E', 85: b'U', 68: b'D', 80: b'P', 113: b'q', 120: b'x', 74: b'J', 71: b'G', 75: b'K', 81: b'Q', 38: b'&', 90: b'Z', 88: b'X', 51: b'3', 36: b'$', 256: b'e ', 257: b'th', 258: b't ', 259: b's ', 260: b'd ', 261: b', ', 262: b'ou', 263: b'er', 264: b'in', 265: b'y ', 266: b'an', 267: b':\n', 268: b'or', 269: b'o ', 270: b'en', 271: b'\n\n', 272: b'ar', 273: b' th', 274: b'on', 275: b'll', 276: b'ha', 277: b',\n', 278: b'.\n\n', 279: b'is ', 280: b'es', 281: b'you', 282: b' s', 283: b'to ', 284: b'and ', 285: b'ow', 286: b'ea', 287: b' m', 288: b' w', 289: b'of', 290: b' h', 291: b'ing', 292: b'om', 293: b' a', 294: b'ch', 295: b'the ', 296: b'st', 297: b' b', 298: b'no', 299: b'ir', 300: b'for', 301: b've ', 302: b'e, ', 303: b'ith', 304: b' the ', 305: b'se', 306: b'li', 307: b'Th', 308: b'll ', 309: b're', 310: b'st ', 311: b'at ', 312: b'An', 313: b'I ', 314: b'ear', 315: b'im', 316: b'it', 317: b'oo', 318: b'gh', 319: b'at', 320: b'is', 321: b'le', 322: b'er ', 323: b'our', 324: b'And ', 325: b"'s ", 326: b'ee', 327: b'not ', 328: b'my ', 329: b';\n', 330: b'ra', 331: b'.\n', 332: b'your', 333: b'ur', 334: b'hat ', 335: b'ri', 336: b'ut ', 337: b'ld ', 338: b'of ', 339: b'O:\n', 340: b'ed ', 341: b'la', 342: b'it ', 343: b'ro', 344: b'ere ', 345: b'es ', 346: b'd, ', 347: b'un', 348: b'EN', 349: b'ke ', 350: b'y, ', 351: b'IN', 352: b' d', 353: b'?\n\n', 354: b'as ', 355: b'fa', 356: b'with', 357: b'have ', 358: b'S:\n', 359: b' c', 360: b'Wh', 361: b'that ', 362: b'ent', 363: b'the', 364: b'ce', 365: b'sh', 366: b'ma', 367: b' p', 368: b'ther', 369: b'be', 370: b'. ', 371: b'AR', 372: b'ce ', 373: b'ing ', 374: b'al', 375: b'; ', 376: b'thou', 377: b's, ', 378: b'me ', 379: b'se ', 380: b'lo', 381: b'ck', 382: b'wh', 383: b'il', 384: b"'d ", 385: b'IO:\n', 386: b'now', 387: b'ill', 388: b'be ', 389: b'ell', 390: b'rea', 391: b' t', 392: b't, ', 393: b'ould ', 394: b'e\n', 395: b' my ', 396: b'ver', 397: b'com', 398: b'he ', 399: b' to ', 400: b' I', 401: b'el', 402: b'US:\n', 403: b'ol', 404: b'di', 405: b' g', 406: b'ay ', 407: b'ter', 408: b'ain', 409: b' you', 410: b'The ', 411: b'le ', 412: b'ion', 413: b' f', 414: b'ru', 415: b'if', 416: b'em', 417: b'and', 418: b'To ', 419: b'igh', 420: b'are ', 421: b'up', 422: b',\nAnd ', 423: b'him', 424: b'ed', 425: b'ill ', 426: b'ord', 427: b'ich', 428: b'ly ', 429: b'ood ', 430: b'UC', 431: b'own', 432: b'his ', 433: b'ING', 434: b' and ', 435: b'con', 436: b'ne', 437: b'ay', 438: b'e.\n\n', 439: b'rom', 440: b'id', 441: b'us', 442: b'oun', 443: b'AN', 444: b'man', 445: b'ag', 446: b'ER', 447: b'OR', 448: b'et ', 449: b'res', 450: b'sel', 451: b' his ', 452: b'e,\n', 453: b'et', 454: b'ca', 455: b' in', 456: b'sha', 457: b'!\n', 458: b'ET', 459: b'That ', 460: b'po', 461: b'qu', 462: b'thy ', 463: b'!\n\n', 464: b'mor', 465: b'ul', 466: b'no ', 467: b'am', 468: b' the', 469: b'A:\n', 470: b'ven', 471: b'by ', 472: b's\n', 473: b'sp', 474: b'KING', 475: b' him', 476: b'this ', 477: b' this ', 478: b'her', 479: b' that ', 480: b'oth', 481: b'?\n', 482: b'ong', 483: b'But ', 484: b'est ', 485: b'o, ', 486: b'but ', 487: b' of', 488: b'For', 489: b'su', 490: b' with', 491: b'ut', 492: b'one ', 493: b'all', 494: b'IC', 495: b'end', 496: b'OL', 497: b'do ', 498: b'I w', 499: b'ome ', 500: b'know', 501: b's,\n', 502: b'sir', 503: b', and ', 504: b'ct', 505: b'us ', 506: b'ess ', 507: b'self', 508: b' st', 509: b'ake ', 510: b'EL', 511: b'king', 512: b'lea', 513: b' wh', 514: b'ard', 515: b'op', 516: b'wor', 517: b' be ', 518: b'ad', 519: b'IUS:\n', 520: b'KING ', 521: b'ARD', 522: b' thou', 523: b'so ', 524: b' your', 525: b'hear', 526: b'ent ', 527: b'mo', 528: b'est', 529: b'to', 530: b'--', 531: b'ci', 532: b'ST', 533: b'My ', 534: b'you ', 535: b'en ', 536: b"'t", 537: b'ous ', 538: b'we ', 539: b'd\n', 540: b'loo', 541: b': ', 542: b'E:\n', 543: b'de', 544: b'! ', 545: b"I'", 546: b' am', 547: b' thy ', 548: b'ON', 549: b' he ', 550: b'in ', 551: b'ran', 552: b'ink', 553: b'sa', 554: b'dea', 555: b'an ', 556: b'ere', 557: b'uch', 558: b' sha', 559: b'ish', 560: b'son', 561: b'ive ', 562: b'from', 563: b'good ', 564: b'ust ', 565: b'sw', 566: b'.\n\nC', 567: b'ab', 568: b'lord', 569: b'As ', 570: b'hath', 571: b'What ', 572: b'.\n\nP', 573: b'a ', 574: b'eak', 575: b'row', 576: b't\n', 577: b'ine ', 578: b'oul', 579: b'ig', 580: b'der', 581: b'You', 582: b'per', 583: b'lov', 584: b'.\n\nL', 585: b'pr', 586: b'like ', 587: b'ARD I', 588: b'Ha', 589: b';\nAnd ', 590: b'RO', 591: b'e to ', 592: b'ess', 593: b'TIO:\n', 594: b'me', 595: b'ic', 596: b'ough', 597: b' sh', 598: b'upon', 599: b'I:\n', 600: b'out ', 601: b'or ', 602: b'y\n', 603: b'ET:\n', 604: b'was ', 605: b'AU', 606: b'pro', 607: b'can', 608: b'what ', 609: b'erv', 610: b'let ', 611: b'ay, ', 612: b'Y ', 613: b'ant', 614: b'id ', 615: b'I have ', 616: b'E ', 617: b'our ', 618: b' but ', 619: b'for ', 620: b' be', 621: b'hea', 622: b'lif', 623: b'as', 624: b'well', 625: b'ey', 626: b'old ', 627: b',\nWh', 628: b'In', 629: b'irst ', 630: b'um', 631: b'? ', 632: b'ang', 633: b'I am', 634: b' of ', 635: b'ist', 636: b'them', 637: b'end ', 638: b'K:\n', 639: b'hat', 640: b'If', 641: b'your ', 642: b'ICH', 643: b'war', 644: b'RICH', 645: b'eep', 646: b'thou ', 647: b'DU', 648: b'DUK', 649: b'ful', 650: b'DUKE ', 651: b'so', 652: b'od', 653: b' as ', 654: b'tt', 655: b'fore ', 656: b'tru', 657: b'ick', 658: b'had ', 659: b'With', 660: b'ble ', 661: b'ight', 662: b'pp', 663: b'ENTIO:\n', 664: b'tim', 665: b'ER:\n', 666: b'ind', 667: b'more ', 668: b'I s', 669: b'they ', 670: b'es, ', 671: b'.\n\nB', 672: b'shall', 673: b'ese ', 674: b'.\n\nKING ', 675: b'.\n\nS', 676: b'will ', 677: b'father', 678: b'ex', 679: b'.\n\nG', 680: b'do', 681: b'; and ', 682: b'Y:\n', 683: b'then', 684: b' her', 685: b'were ', 686: b' all', 687: b'O, ', 688: b'INC', 689: b'ow ', 690: b' me ', 691: b"e's ", 692: b'bl', 693: b'He ', 694: b'lor', 695: b'.\n\nM', 696: b'ose ', 697: b'ign', 698: b'bro', 699: b'to the ', 700: b'ry ', 701: b'ugh', 702: b'Of', 703: b' me', 704: b'ep', 705: b'very ', 706: b'ome', 707: b'in the ', 708: b'ence', 709: b'\nTo ', 710: b'AB', 711: b'will', 712: b'fri', 713: b'death', 714: b'ence ', 715: b'd,\n', 716: b' a ', 717: b'ight ', 718: b'par', 719: b'any ', 720: b'look', 721: b'aw', 722: b'make ', 723: b"I'll ", 724: b'LO', 725: b'RICHARD I', 726: b'First ', 727: b'EST', 728: b'ther ', 729: b'new', 730: b'their', 731: b' what ', 732: b'UCH', 733: b'iv', 734: b'would ', 735: b'ce, ', 736: b's and ', 737: b'gra', 738: b'ge', 739: b'arm', 740: b'LOUC', 741: b'LOUCEST', 742: b'LOUCESTER:\n', 743: b'yet ', 744: b'fair', 745: b'vo', 746: b'rown', 747: b'EEN', 748: b'thee ', 749: b' their', 750: b'This ', 751: b'which', 752: b' so ', 753: b'Thou', 754: b'LI', 755: b'ure ', 756: b' we ', 757: b'mad', 758: b'yself', 759: b'she ', 760: b'ef', 761: b'ster', 762: b'onour', 
......
763: b'ev', 764: b', my ', 765: b'liv', 766: b'ell ', 767: b'love ', 768: b'eet ', 769: b'ect', 770: b'ind ', 771: b' them',
 772: b'of the ', 773: b'than', 774: b'did ', 775: b'QU', 776: b'QUEEN', 777: b'VINC', 778: b'VINCENTIO:\n', 779: b'shall ',
780: b'Com', 781: b'OF', 782: b'OF ', 783: b'off', 784: b'not', 785: b'urn', 786: b'Mar', 787: b' sp', 788: b'eed', 789: b'thing', 790: b'with ', 791: b' for', 792: b'AM', 793: b'vi', 794: b'een', 795: b'HEN', 796: b'pla', 797: b"o'", 798: b'ak', 799: b'again', 800: b'sir, ', 801: b'use ', 802: b'ght', 803: b'give ', 804: b'\nAnd ', 805: b'y,\n', 
......
806: b'go', 807: b'Go', 808: b'all ', 809: b'come ', 810: b'So ', 811: b'HENR', 812: b'HENRY ', 813: b'ec', 814: b'mar', 815: b"'tis ", 816: b'ES', 817: b'sed ', 818: b'ght ', 819: b'ge ', 820: b':\nA', 821: b'ore ', 822: b' hear', 823: b'take ', 824: b'entle', 825: b'dis', 826: b'ORI', 827: b'ng', 828: b'ous', 829: b'other', 830: b'ber', 831: b'her ', 832: b'du', 833: b'DUKE VINCENTIO:\n', 834: b' is ', 835: b'QUEEN ', 836: b'jo', 837: b'ES:\n', 838: b'Is ', 839: b'ower', 840: b"e'", 841: b'one', 842: b'men', 843: b'YOR', 844: b'YORK:\n', 845: b'coun', 846: b'ap', 847: b'art ', 848: b'ust', 849: b'ate ', 850: b'des', 851: b'We ', 852: b'ation', 853: b'Or', 854: b'speak', 855: b' it ', 856: b'fi', 857: b'INIUS:\n', 858: b' not ', 859: b'pra', 860: b"'d", 861: b'tw', 862: b':\nN', 863: b' com', 864: b'iz', 865: b' than', 866: b'may ', 867: b'orn', 868: b'you, ', 869: b'es\n', 870: b'ac', 871: b"'T", 872: b'It ', 873: b'much', 874: b'ED', 875: b'EDW', 876: b'land', 877: b'augh', 878: b',--', 879: b'ost ', 880: b'reat ', 881: b'should ', 882: b'Which', 883: b'TH', 884: b'ook', 885: b'gain', 886: b'when', 887: b'UM', 888: b'Why, ', 889: b'bo', 890: b'AL', 891: b'ter ', 892: b'I m', 893: b'most ', 894: b'long', 895: b'fear', 896: b' hea', 897: b'ound', 898: b' I ', 899: b'IS', 900: b'ts ', 901: b'some ', 902: b'ELL', 903: b';\nFor', 904: b'cond ', 905: b'ted ', 906: b'ant ', 907: b'Ed', 908: b'think', 909: b'noble ', 910: b'ord ', 911: b'ack', 912: b"'st ", 913: b'OM', 914: b'less ', 915: b',\nTo ', 916: b'ME', 917: b'hat, ', 918: b'go ', 919: b',\nThat ', 920: b'are', 921: b'how', 922: b'AP', 923: b'ROME', 924: b'ROMEO:\n', 925: b'ENEN', 926: b'ENENIUS:\n', 927: b'ither', 928: b' man', 929: b'e, and ', 930: b'here ', 931: b'By ', 932: b'must ', 933: b'pres', 934: b'af', 935: b'rem', 936: b'ETR', 937: b'ETRUCH', 938: b'ETRUCHIO:\n', 939: b'rep', 940: b's to ', 941: b' by ', 942: b'tell', 943: b'ip', 944: b'ot ', 945: b'How', 946: b'ly', 947: b'ment', 948: b's of', 949: b'ard ', 950: b'God ', 951: b'econd ', 952: b'gu', 953: b'\nA', 954: b'dy ', 955: b'lord, ', 956: b'ret', 957: b'Come, ', 958: b'\nThe ', 959: b'ince ', 960: b'on ', 961: b'Rome', 962: b'ort', 963: b'ONT', 964: b'oll', 965: b'and, ', 966: b'e.\n', 967: b':\nTh', 968: b' from', 969: b':\nS', 970: b'friend', 971: b'ORIOL', 972: b'ORIOLAN', 973: b' at ', 974: b'cannot ', 975: b' shall ', 976: b'old', 977: b'ORIOLANUS:\n', 978: b'e?\n\n', 979: b'rong', 980: b'sc', 981: b'ere is ', 982: b'day', 983: b'.\n\nKING RICHARD I', 984: b'Be', 985: b'that', 986: b'ry', 987: b'pe', 988: b'eal', 989: b'ss', 990: b'na', 991: b'queen', 992: b'Rich', 993: b'wick', 994: b'.\n\nFirst ', 995: b'ness ', 996: b'ren', 997: b'atch', 998: b'urse', 999: b'itiz', 1000: b'itizen', 1001: b'too ', 1002: b'say ', 1003: b' ha', 1004: b'ound ', 1005: b'INA:\n', 1006: b's of ', 1007: b'rough', 1008: b' she ', 1009: b' her ', 1010: b' will ', 1011: b'bear', 1012: b',\nS', 1013: b' con', 1014: b'io', 1015: b'thee', 1016: b'ast', 1017: b'II:\n', 1018: b'lie', 1019: b'ise ', 1020: b'mon', 1021: b' they ', 1022: b'see ', 1023: b':\nThe ', 1024: b' gra', 1025: b'ble', 1026: b':\nAnd ', 1027: b'eed ', 1028: b'cont', 1029: b'to be ', 1030: b' you ', 1031: b"I'll", 1032: b' such', 1033: b'ild', 1034: b'You ', 1035: b'Your', 1036: b'War', 1037: b'plea', 1038: b'ty ', 1039: b'I do ', 1040: b'it is ', 1041: b'.\n\nGLOUCESTER:\n', 1042: b'Warwick', 1043: b'Un', 1044: b'pre', 1045: b'On', 1046: b's, and ', 1047: b'over', 1048: b'doth', 1049: b'ure', 1050: b' to', 1051: b'ongu', 1052: b're ', 1053: b'His ', 1054: b'AD', 1055: b'OF YORK:\n', 1056: b'oman', 1057: b'I will ', 1058: b'brea', 1059: b'tain', 1060: b"'Tis ", 1061: b'uck', 1062: b'Now', 1063: b'ISAB', 1064: b'ISABELL', 1065: b'ISABELLA:\n', 1066: b'fl', 1067: b'\nThat ', 1068: b' thee ', 1069: b'.\n\nDUKE VINCENTIO:\n', 1070: b'RAN', 1071: b'ity ', 1072: b' on', 1073: b'I know', 1074: b' will', 1075: b'ark', 1076: b'Let ', 1077: b'not, ', 1078: b'And, ', 1079: b'ew', 1080: b'call', 1081: b' should ', 1082: b'ing, ', 1083: b'Lord ', 1084: b'JU', 1085: b'JULI', 1086: b'JULIET:\n', 1087: b'EONT', 1088: b'EONTES:\n', 1089: b'a p', 1090: b'Sir', 1091: b'es,\n', 1092: b'nor', 1093: b'there', 1094: b'night', 1095: b'entleman', 
......
1096: b'ison', 1097: b'ed\n', 1098: b'hav', 1099: b's:\n', 1100: b'Than', 1101: b'er:\n', 1102: b'wif', 1103: b'ath', 1104: b'a b', 
1105: b'urder', 1106: b'ADY ', 1107: b'cl', 1108: b'ut, ', 1109: b' these ', 1110: b'VOL', 1111: b' shall', 1112: b'ward ', 
1113: b'brother', 1114: b'ENC', 1115: b'ENCE:\n', 1116: b'ever', 1117: b'such', 1118: b'let', 1119: b'tun', 1120: b'the s', 
1121: b' can', 1122: b' your ', 1123: b'down', 1124: b'made ', 1125: b'ed, ', 1126: b'ile ', 1127: b'ud', 1128: b'litt', 
1129: b's.\n\n', 1130: b'ork', 1131: b'ance ', 1132: b'tra', 1133: b' think', 1134: b'ICINIUS:\n', 1135: b's.\n', 1136: b'never', 
1137: b'keep', 1138: b'I would ', 1139: b'What, ', 1140: b'atter', 1141: b'cour', 1142: b'Well', 1143: b"hat's ", 1144: b'ring', 
1145: b'en, ', 1146: b'Nor', 1147: b"'t ", 1148: b'word', 1149: b'hand', 1150: b'char', 1151: b'mer', 1152: b'leave ', 1153: b'MAR', 1154: b'ass', 1155: b'rief', 1156: b'lar', 1157: b'law', 1158: b'EY:\n', 1159: b'other ', 1160: b'it, ', 1161: b'eel', 1162: b'a m', 1163: b'emp', 1164: b'cious ', 1165: b'way', 1166: b'fir', 1167: b'ice ', 1168: b'Be ', 1169: b'my lord', 1170: b'UCIO:\n', 1171: b'earth', 1172: b' our', 1173: b'bra', 1174: b'TI', 1175: b'there ', 1176: b'EDWARD I', 1177: b'EDWARD IV', 1178: b'Citizen', 1179: b'alk', 1180: b'ood', 1181: b'ff', 1182: b'ardon', 1183: b'nam', 1184: b'for the ', 1185: b'min', 1186: b'daugh', 1187: b' thee', 1188: b'RI', 1189: b'elp', 1190: b'Have ', 1191: b' su', 1192: b'ten', 1193: b'me, ', 1194: b"' ", 1195: b'hou', 1196: b', that ', 1197: b'been', 1198: b'ers ', 1199: b'fu', 1200: b'ry, ', 1201: b'yal', 1202: b'York', 1203: b'comes ', 1204: b'The', 1205: b'ile', 1206: b' do ', 1207: b'these ', 1208: b'eech', 1209: b'Hen', 1210: b' me, ', 1211: b'e:\n', 1212: b'.\n\nPETRUCHIO:\n', 1213: b' to the ', 1214: b'you m', 1215: b'St', 1216: b'ail', 1217: b'crown', 1218: b'out', 1219: b' all ', 1220: b' was ', 1221: b'QUEEN EL', 1222: b'QUEEN ELI', 1223: b'QUEEN ELIZ', 1224: b'QUEEN ELIZAB', 1225: b'QUEEN ELIZABET', 1226: b'QUEEN ELIZABETH', 1227: b'nat', 1228: b'tongu', 1229: b'ward', 1230: b'e;\n', 1231: b'orrow', 1232: b'int', 1233: b'though', 1234: b'ee ', 1235: b'?\n\nB', 1236: b'ree ', 1237: b'usb', 1238: b'; but ', 1239: b'a w', 1240: b'way ', 1241: b'.\n\nMENENIUS:\n', 1242: b'car', 1243: b'ellow', 1244: b'by the ', 1245: b'pa', 1246: b'?\n\nP', 1247: b'lack', 1248: b'say', 1249: b'great ', 1250: b' good ', 
......
1251: b'is the ', 1252: b'S ', 1253: b'to my ', 1254: b'Serv', 1255: b'heaven'}

"""
