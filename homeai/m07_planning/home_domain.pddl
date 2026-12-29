(define (domain homemind)
  (:predicates
    (At ?loc)
    (Adjacent ?from ?to)
    (Light ?d)
    (Blinds ?b)
    (Door ?door)
    (Appliance ?a)
    (Thermostat ?t)
    (Alarm ?al)
    (On ?d)
    (Off ?d)
    (Dimmed ?d)
    (Locked ?door)
    (Unlocked ?door)
    (Closed ?b)
    (Open ?b)
    (Armed ?al)
    (Disarmed ?al)
    (Cool ?t)
    (EcoTemp ?t)
    (Occupied ?r)
  )

  (:action Walk
    :parameters (?from ?to)
    :precondition (and (At ?from) (Adjacent ?from ?to))
    :effect (and (At ?to) (not (At ?from)))
  )

  (:action TurnOn
    :parameters (?d)
    :precondition (and (Off ?d))
    :effect (and (On ?d) (not (Off ?d)) (not (Dimmed ?d)))
  )

  (:action TurnOff
    :parameters (?d)
    :precondition (and (On ?d))
    :effect (and (Off ?d) (not (On ?d)) (not (Dimmed ?d)))
  )

  (:action Dim
    :parameters (?d)
    :precondition (and (Light ?d) (On ?d))
    :effect (and (Dimmed ?d))
  )

  (:action Lock
    :parameters (?door)
    :precondition (and (Door ?door) (Unlocked ?door))
    :effect (and (Locked ?door) (not (Unlocked ?door)))
  )

  (:action Unlock
    :parameters (?door)
    :precondition (and (Door ?door) (Locked ?door) (Disarmed alarm_siren))
    :effect (and (Unlocked ?door) (not (Locked ?door)))
  )

  (:action CloseBlinds
    :parameters (?b)
    :precondition (and (Blinds ?b) (Open ?b))
    :effect (and (Closed ?b) (not (Open ?b)))
  )

  (:action OpenBlinds
    :parameters (?b)
    :precondition (and (Blinds ?b) (Closed ?b))
    :effect (and (Open ?b) (not (Closed ?b)))
  )

  (:action SetThermostatCool
    :parameters (?t)
    :precondition (and (Thermostat ?t))
    :effect (and (Cool ?t) (not (EcoTemp ?t)))
  )

  (:action SetThermostatEco
    :parameters (?t)
    :precondition (and (Thermostat ?t))
    :effect (and (EcoTemp ?t) (not (Cool ?t)))
  )

  (:action ArmAlarm
    :parameters (?al)
    :precondition (and (Alarm ?al) (Disarmed ?al) (Locked front_door_lock))
    :effect (and (Armed ?al) (not (Disarmed ?al)))
  )

  (:action DisarmAlarm
    :parameters (?al)
    :precondition (and (Alarm ?al) (Armed ?al))
    :effect (and (Disarmed ?al) (not (Armed ?al)))
  )

  (:action StartAppliance
    :parameters (?a)
    :precondition (and (Appliance ?a) (Off ?a))
    :effect (and (On ?a) (not (Off ?a)))
  )
)
