i am building resraurnat order management ai agent sysyem using langraph 
i will explain you very clearly what i want what is architecture i will also explain in the end i will give you test cases to simulate to tell me whtethe r they pass or not 


the rough plan is 
there will be user when the code runs the user will an order this will be taken this oder should go to the llm the order as of now should contain dish and the required qualtity 
for simplicity purpose for now we will limit the order to one particular dish whther qualtity the user wants 
the llm will have to extract the order name and the quantity from the user input if the  useer input is unrealted to food ordering the llm should not process that and tell user same  thing that is an agent of food ordering and not genereal ai agent 

once the llm has order dish quantity it willl send that to a node called order_confirm 
the task of this order confirm is to look at the menu ( iwll tell you the menu latter in this promt)
the /n this node is  will decide of 3 cases
the order is avlable 
the order i partially at avaiable m ears quantity is not sufficent
the order is not avaialable at all (dish ebinng not in tje menu or 0 quantity available)
it will put this in the satus of the state ( i will tell u the exact content of the langgraph state as )

once the llm recieved this 
if the stautus is confirmed it should xcall another node called coook 
if the satus is parail or not available it should again promty the user to decide 
the user can either place a new order or can confirm if he wants to go aheead with the partial order 

this order retiers will be limited to 3 attempts if after 3 attempts the user is not satisfied then system will come to the end node

now when the cook node is called therre can be 2 casees
either cook is done with oder
or 
and if the cook fails (we can use prob  function) 60% 40 of failing 
if the cook fails there should be 1 more attempt allowed to cook to succed if the cook failed evn after these 

the the llm should issues a apology to the usee and come to end state

if the cook succed the satus will be ready 
and the next node will be called which server
similarlly to cook this will also have 2 cases
server pass and fail 
this also tries to 2 retry attempt
if the server succedds the satus should become the llm and should ussies to meesage to user order done
and if not apology

if the servee succed should become the llm should a message the user saying your order is compelte  if seerver fails then cook becalled one more time to retry 
note that if cook has exhusted its retry attempts then it should not cook agin and llm have to sploguy

now the state of langgraph


there should be annotated mesage betwwen llm and user
there should order detailes
dish names as str
requored quantity as string
available quantity  as str
order_confirm will write the avilable quantity by reading the menu 
the llm should get to know the order status by reading the state 
if a dish is not avaible in the menu then oderconfirm should write 0 as avaial quantity 

then there should be status 

each node will update the status as specified in the aboove
then order retry attempts which are 3 
cook retry attempts which are 2
 server retry attemps whoich are 2
 eaahc time a failure happned and a node is retryinf it should dierennt the counter
 if any retry counter becomes  0 it means it is over llm should understsand whter it ihas to give or rety in ther end there should be final resulkt wheteher order is complted or failed
 write the code and ask if there are any open questions from your side then ask i will give you some  test sceneiaors to  later on

 menu = burger  = 10 
 pizza = 20
  sandwich = 4 


  TC1 = a user asks a unrelated question then he places a ordeere which is partial then he rejects the partil and wantss to order again 
  again he orders a dish whch is not available and again her oders a dish which is not avialable expected end due to order retry 


  TC2= user paces a order which can be avaiable coook makes it fails once 
  cook again succcess 
  sever fsils once 
  cook retries success 
  server does success 
  overall success

  TC3= 
  user order partial 
  doesnt not want partial 
  order agaian fully avaiavlbe; cooks cooks it fails 
  makes again success
  serve fails 
  cook retires success
  serve fails again
  cook does not retry due to return echusted
  overall fail
  