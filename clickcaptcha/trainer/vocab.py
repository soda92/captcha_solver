"""Common Chinese characters used for synthetic click-CAPTCHA pretraining.

The real gateways draw from a much larger pool; this list only needs to cover
enough shapes for an embedder to learn "same glyph under rotation/scale". A
character outside the list can still be evaluated (it is simply unseen during
synthetic training).
"""

CHARS = (
    "的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感见明问力理尔点文几定本公特做外孩相西果走将月十实向声车全信重三机工物气每并别真打太新比才便夫再书部水像眼等体却加电主界门利海受听表德少克代员许稜先口由死安写性马光白或住难望教命花结乐色更拉东神记处让母父应直字场平报友关放至张认接告入笑内英军候民岁往何度山觉路带万男边风解叫任金快原满反商成数代集思每根干接群将证反处世做具须受处根商原想料石包系准精热且族微交笑红黄蓝绿紫黑白灰名大印通忽元到焦稀遇没室弱宗宜")
