# Exp1 示例“因素卡”（由先例诱导，无 LLM）

说明：因素 = 先例 vs 其他类先例的 TF-IDF 均值差 top 词/二元组，权重为差值；仅离线模拟，不含语义归并。

## 4class（每类 5 条先例）
- **nta** 因素: cocktail(0.05), like total(0.05), respond saying(0.04), athiest(0.04), communion(0.04), sweater(0.04), explained reasoning(0.04), actually mad(0.04), town college(0.04), bra(0.04), cause(0.03), appease(0.03)
- **yta** 因素: trying turn(0.05), https imgur(0.05), imgur com(0.05), imgur(0.05), win(0.05), gritty(0.04), turn lights(0.04), com(0.04), https(0.04), employ(0.04), lights(0.04), small community(0.04)
- **esh** 因素: irritated(0.04), scouts(0.04), aquarium(0.04), marshmallows(0.04), gallon(0.04), partys(0.04), movie(0.04), afford going(0.04), girls went(0.04), mum decided(0.03), scout(0.03), know happened(0.03)
- **nah** 因素: layoffs(0.05), attend(0.05), rick(0.04), walk dogs(0.04), photography(0.04), laid(0.04), photographer(0.04), events(0.03), optional(0.03), taking picture(0.03), home late(0.03), right subreddit(0.03)

先例样例（4class）:
  - [nta] aita for not drinking communion wine
  - [nta] aita for not going to my friend's birthday party cause of the dress code?
  - [yta] aita for getting upset at my wife trying to turn the light on when i'm trying to sleep.
  - [yta] aita for being frustrated with my mom for drinking before meeting my girlfriends conservative parent
  - [esh] wibta for cancelling on family friends coming to stay with me after my mother invited them?
  - [esh] aita for backseat driving and then telling the other person to not backseat drive me anymore if i ca
  - [nah] aita for ignoring a would-be friend
  - [nah] aita for looking for someone else immediately after breaking up with my ex

## binary_asshole（每类 5 条先例）
- **not_asshole** 因素: hate(0.05), hubby(0.04), quit drinking(0.04), don hate(0.04), stop drinking(0.04), ghosting(0.04), clear(0.04), wine(0.03), decided quit(0.03), feel trust(0.03), drinking(0.03), dates guy(0.03)
- **asshole** 因素: guinea pig(0.07), guinea(0.06), pig(0.05), ring(0.05), animals(0.04), friend try(0.04), told personal(0.04), eating(0.04), wife(0.04), meats(0.04), pigs(0.04), girlfriend kids(0.04)

先例样例（binary_asshole）:
  - [not_asshole] aita for hating a kid?
  - [not_asshole] aita for telling my ex that i don't care about her?
  - [asshole] aita for suggesting (to my wife) that i think her brother is selfish and doesn't care about our fami
  - [asshole] wibta if i told my guinea pig obsessed friend that i would try cuy if i had the opportunity to?
